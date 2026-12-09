
#                 rank 0          rank 1          rank 2          rank 3
# 1. get batch    8 seqs (A)      8 seqs (B)      8 seqs (C)      8 seqs (D)    ← different data
# 2. forward      loss_0          loss_1          loss_2          loss_3
# 3. zero_grad    clear           clear           clear           clear
# 4. backward     grads_0         grads_1         grads_2         grads_3       ← different gradients
#                    └───────────────┴───── all_reduce ÷ 4 ───┴───────────────┘  ➌
# 5. (after)      avg grads       avg grads       avg grads       avg grads     ← IDENTICAL gradients
# 6. opt.step     update          update          update          update        ← IDENTICAL update
# run command: OMP_NUM_THREADS=1 torchrun --nproc_per_node=4 step1_data_parallel.py
import time
import torch
import torch.distributed as dist
from data import load_data, get_batch
from model import GPT, GPTConfig

GLOBAL_BATCH = 32
STEPS = 300
LR = 1e-3


def all_reduce_gradients(model, world):
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    flat = torch.cat([g.view(-1) for g in grads])   # 1. pack all 818,176 gradients into ONE tensor
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)      # 2. ONE all-reduce
    flat /= world                                    # 3. average
    i = 0
    for g in grads:                                  # 4. unpack back into each gradient
        n = g.numel()
        g.copy_(flat[i:i + n].view_as(g))
        i += n


def check_correctness(rank, world, d):
    cfg = GPTConfig(vocab_size=d["vocab_size"], n_layers=2, sequence_length=16)
    torch.manual_seed(0)
    reference = GPT(cfg).double()
    model = GPT(cfg).double()
    model.load_state_dict(reference.state_dict())
    full_batch = 8
    x, y = get_batch(
        d["train"], full_batch, cfg.sequence_length, torch.Generator().manual_seed(123)
    )

    # one process, full batch
    _, ref_loss = reference(x, y)
    ref_loss.backward()

    # Data Parallelsim
    per_rank = full_batch // world
    start = rank * per_rank
    end = (rank + 1) * per_rank
    xs, ys = x[start:end], y[start:end]
    _, loss = model(xs, ys)
    loss.backward()
    all_reduce_gradients(model, world)

    max_diff = max(
        (p.grad - q.grad).abs().max().item()
        for p, q in zip(model.parameters(), reference.parameters())
    )
    print(
        f"[rank {rank}] my slice = samples {rank * per_rank}..{(rank + 1) * per_rank - 1} | "
        f"max gradient difference vs single process: {max_diff:.2e}"
    )
    dist.barrier()
    if rank == 0:
        print("CHECK PASSED\n" if max_diff < 1e-10 else "CHECK FAILED\n")


def train(rank,world,d):
    cfg = GPTConfig(vocab_size=d["vocab_size"])
    torch.manual_seed(1337)
    model = GPT(cfg)
    for p in model.parameters():
        dist.broadcast(p.data, src=0)
    
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    per_rank = GLOBAL_BATCH // world
    gen = torch.Generator().manual_seed(1000 + rank)
    if rank == 0:
        print(f"training: {world} processes x {per_rank} sequences = global batch {GLOBAL_BATCH}")
    
    t0 = time.time()
    for step in range(STEPS + 1):
        x,y = get_batch(d["train"], per_rank, cfg.sequence_length, gen)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        all_reduce_gradients(model, world)
        opt.step()
        if step % 50 == 0:
            avg = loss.detach().clone()
            dist.all_reduce(avg)
            if rank == 0:
                print(f"step {step:4d} | train loss {avg.item() / world:.3f} | {time.time() - t0:.1f}s")

        
        
    checksum = torch.stack([p.detach().sum() for p in model.parameters()]).sum().double()
    lo, hi = checksum.clone(), checksum.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(f"weights identical on all ranks: {torch.isclose(lo, hi).item()}")
        model.eval()
        with torch.no_grad():
            vx, vy = get_batch(d["val"], 64, cfg.sequence_length, torch.Generator().manual_seed(0))
            _, vloss = model(vx, vy)
        print(f"val loss {vloss.item():.3f}")
        
                
def main():
    dist.init_process_group("gloo")       # "nccl" on real GPUs
    rank, world = dist.get_rank(), dist.get_world_size()
    d = load_data()
    check_correctness(rank, world, d)
    train(rank, world, d)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()