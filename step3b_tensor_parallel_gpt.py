"""Step 3b: a full tensor-parallel GPT that trains.

Every Block uses TensorParallelAttention (Step 3) and TensorParallelMLP (Step 2).
Embeddings, layer norms and the output head are small, so every rank keeps a FULL
copy of them (duplicated), just like Megatron does for layer norms.

1) Check: the tensor-parallel GPT gives the same logits, loss and gradients as your GPT.
2) Train: all ranks see the SAME data (tensor parallelism splits the model, not the data),
   so the loss curve should match step0_single.py.

Run:  OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo0 torchrun --standalone --local-addr=127.0.0.1 --nproc_per_node=4 step3b_tensor_parallel_gpt.py
"""
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from data import get_batch, load_data
from model import GPT, GPTConfig
from step2_tensor_parallel import ColumnParallelLinear, RowParallelLinear, TensorParallelMLP
from step3_parallel_attention import TensorParallelAttention

STEPS = 300
BATCH_SIZE = 32
LR = 1e-3


# ---------------------------------------------------------------- the model
class TensorParallelBlock(nn.Module):
    """Same as your Block: only attn and mlp are swapped for their tensor-parallel versions."""

    def __init__(self, cfg, world):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.h)                         # duplicated on every rank
        self.attn = TensorParallelAttention(cfg, world)        # split: my heads
        self.ln2 = nn.LayerNorm(cfg.h)                         # duplicated on every rank
        self.mlp = TensorParallelMLP(cfg, world)               # split: my detectors

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TensorParallelGPT(nn.Module):
    """Same as your GPT: only the Blocks are tensor parallel."""

    def __init__(self, cfg, world):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.h)          # duplicated
        self.pos_embed = nn.Embedding(cfg.sequence_length, cfg.h)       # duplicated
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TensorParallelBlock(cfg, world) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.h)                                 # duplicated
        self.head = nn.Linear(cfg.h, cfg.vocab_size, bias=False)        # duplicated

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.token_embed(idx) + self.pos_embed(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """EVERY rank must call this together (each forward does all-reduces),
        and they must sample the same characters, so seed the sampling identically."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.sequence_length:])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


# ---------------------------------------------------------------- full model ↔ my slice
def my_slice(tp_model, name, full_tensor, rank):
    """The piece of a full-model tensor that this rank owns, for parameter `name`."""
    module_name, param_name = name.rsplit(".", 1)
    module = tp_model.get_submodule(module_name)
    if isinstance(module, ColumnParallelLinear):              # my output rows (paper: columns)
        n = module.out_per_rank
        mine = slice(rank * n, (rank + 1) * n)
        return full_tensor[mine] if param_name == "bias" else full_tensor[mine, :]
    if isinstance(module, RowParallelLinear):                 # my input columns (paper: rows)
        n = module.in_per_rank
        mine = slice(rank * n, (rank + 1) * n)
        return full_tensor if param_name == "bias" else full_tensor[:, mine]
    return full_tensor                                        # duplicated: the whole thing


@torch.no_grad()
def load_from_full(tp_model, full_model, rank):
    for name, p in tp_model.named_parameters():
        p.copy_(my_slice(tp_model, name, full_model.get_parameter(name), rank))


def count(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- 1) correctness check
def check_correctness(rank, world, d):
    cfg = GPTConfig(vocab_size=d["vocab_size"], n_layers=2, sequence_length=16)
    torch.manual_seed(0)
    full = GPT(cfg).double()
    tp = TensorParallelGPT(cfg, world).double()
    load_from_full(tp, full, rank)

    x, y = get_batch(d["train"], 8, cfg.sequence_length, torch.Generator().manual_seed(123))
    logits_ref, loss_ref = full(x, y)
    logits_tp, loss_tp = tp(x, y)
    loss_ref.backward()
    loss_tp.backward()

    grad_diff = max(
        (p.grad - my_slice(tp, name, full.get_parameter(name).grad, rank)).abs().max().item()
        for name, p in tp.named_parameters())
    diffs = {
        "logits": (logits_tp - logits_ref).abs().max().item(),
        "loss": abs(loss_tp.item() - loss_ref.item()),
        "all gradients": grad_diff,
    }
    worst = max(diffs.values())
    print(f"[rank {rank}] " + " | ".join(f"{k}: {v:.1e}" for k, v in diffs.items()))
    dist.barrier()
    if rank == 0:
        print("CHECK PASSED\n" if worst < 1e-10 else "CHECK FAILED\n")


# ---------------------------------------------------------------- 2) training
def train(rank, world, d):
    cfg = GPTConfig(vocab_size=d["vocab_size"])
    torch.manual_seed(1337)
    full = GPT(cfg)                                   # same starting weights as step0_single.py
    model = TensorParallelGPT(cfg, world)
    load_from_full(model, full, rank)                 # keep only my slice
    del full

    if rank == 0:
        print(f"parameters: full GPT {count(GPT(cfg)):,} | per rank {count(model):,} "
              f"({100 * count(model) / count(GPT(cfg)):.0f}%)")

    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(1000)         # SAME data on every rank (like step 0)

    t0 = time.time()
    for step in range(STEPS + 1):
        x, y = get_batch(d["train"], BATCH_SIZE, cfg.sequence_length, gen)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()                                    # no gradient all-reduce: each rank owns different weights
        if step % 50 == 0 and rank == 0:
            print(f"step {step:4d} | train loss {loss.item():.3f} | {time.time() - t0:.1f}s")

    # The DUPLICATED parts (embeddings, layer norms, head, row biases) must still match on every rank.
    dup = [p for n, p in model.named_parameters()
           if not isinstance(model.get_submodule(n.rsplit(".", 1)[0]), (ColumnParallelLinear, RowParallelLinear))
           or n.endswith("proj.bias") or n.endswith("fc_b.bias")]
    checksum = torch.stack([p.detach().sum() for p in dup]).sum().double()
    lo, hi = checksum.clone(), checksum.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)

    model.eval()
    with torch.no_grad():
        vx, vy = get_batch(d["val"], 64, cfg.sequence_length, torch.Generator().manual_seed(0))
        _, vloss = model(vx, vy)                      # every rank runs it: forward needs all-reduces
        torch.manual_seed(42)                         # identical sampling on every rank
        sample = model.generate(torch.tensor([d["encode"]("ROMEO:")]), 200)[0].tolist()
    if rank == 0:
        print(f"duplicated weights identical on all ranks: {torch.isclose(lo, hi).item()}")
        print(f"val loss {vloss.item():.3f}")
        print("\n--- sample ---\n" + d["decode"](sample))


def main():
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    d = load_data()
    check_correctness(rank, world, d)
    train(rank, world, d)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()