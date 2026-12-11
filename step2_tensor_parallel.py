"""Step 2: tensor parallelism for the MLP (Megatron-LM, Section 3).

A is split by COLUMNS (each rank owns some of the 4h outputs), GeLU runs locally,
B is split by ROWS (each rank owns the matching inputs), then ONE all-reduce adds
the partial results. f and g are the two communication operators.

Run:  OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo0 torchrun --standalone --local-addr=127.0.0.1 --nproc_per_node=4 step2_tensor_parallel.py
"""
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from model import MLP, GPTConfig


# ---------------------------------------------------------------- f and g
class CopyToTensorParallel(torch.autograd.Function):
    """f: forward = identity, backward = all-reduce (x was used by every rank)."""

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad):
        grad = grad.clone()
        # dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        return grad


class ReduceFromTensorParallel(torch.autograd.Function):
    """g: forward = all-reduce (add the partial sums), backward = identity."""

    @staticmethod
    def forward(ctx, x):
        x = x.clone()
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad


# ---------------------------------------------------------------- parallel layers
class ColumnParallelLinear(nn.Module):
    """Holds out_features/world of the OUTPUT columns of A (paper view).
    PyTorch stores weight as (out, in), so we keep a slice of its ROWS."""

    def __init__(self, in_features, out_features, world):
        super().__init__()
        assert out_features % world == 0
        self.out_per_rank = out_features // world
        self.weight = nn.Parameter(torch.empty(self.out_per_rank, in_features))
        self.bias = nn.Parameter(torch.empty(self.out_per_rank))

    def forward(self, x):                                   # x: (B, T, in) full, same on every rank
        x = CopyToTensorParallel.apply(x)                   # f
        return F.linear(x, self.weight, self.bias)          # (B, T, out/world) complete values


class RowParallelLinear(nn.Module):
    """Holds in_features/world of the INPUT rows of B (paper view).
    PyTorch stores weight as (out, in), so we keep a slice of its COLUMNS."""

    def __init__(self, in_features, out_features, world):
        super().__init__()
        assert in_features % world == 0
        self.in_per_rank = in_features // world
        self.weight = nn.Parameter(torch.empty(out_features, self.in_per_rank))
        self.bias = nn.Parameter(torch.empty(out_features))  # FULL bias, added once

    def forward(self, x_part):                               # x_part: (B, T, in/world)
        partial = F.linear(x_part, self.weight)              # (B, T, out) partial sum, NO bias
        total = ReduceFromTensorParallel.apply(partial)      # g: add the partial sums
        return total + self.bias                             # bias added ONCE, after the sum


class TensorParallelMLP(nn.Module):
    def __init__(self, cfg, world):
        super().__init__()
        self.fc_a = ColumnParallelLinear(cfg.h, 4 * cfg.h, world)   # A: 128 -> 512, split by columns
        self.fc_b = RowParallelLinear(4 * cfg.h, cfg.h, world)      # B: 512 -> 128, split by rows
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):                    # (B, T, 128)
        h = F.gelu(self.fc_a(x))             # (B, T, 128) = my 128 of the 512 detectors
        return self.drop(self.fc_b(h))       # (B, T, 128) full output, same on every rank

    @torch.no_grad()
    def load_from_full(self, full_mlp, rank):
        """Copy this rank's slice out of a normal MLP's weights."""
        n = self.fc_a.out_per_rank
        mine = slice(rank * n, (rank + 1) * n)
        self.fc_a.weight.copy_(full_mlp.fc_a.weight[mine, :])   # rows of PyTorch weight = output columns
        self.fc_a.bias.copy_(full_mlp.fc_a.bias[mine])
        self.fc_b.weight.copy_(full_mlp.fc_b.weight[:, mine])   # columns of PyTorch weight = input rows
        self.fc_b.bias.copy_(full_mlp.fc_b.bias)


# ---------------------------------------------------------------- correctness check
def check_correctness(rank, world):
    cfg = GPTConfig()
    torch.manual_seed(0)
    full = MLP(cfg).double()                                   # the reference: a normal MLP
    tp = TensorParallelMLP(cfg, world).double()
    tp.load_from_full(full, rank)

    g = torch.Generator().manual_seed(123)                     # SAME input on every rank
    x = torch.randn(4, 16, cfg.h, generator=g, dtype=torch.float64)
    target = torch.randn(4, 16, cfg.h, generator=g, dtype=torch.float64)

    x_ref = x.clone().requires_grad_()
    x_tp = x.clone().requires_grad_()

    out_ref = full(x_ref)
    out_tp = tp(x_tp)
    (out_ref * target).sum().backward()                        # any loss works; this one is simple
    (out_tp * target).sum().backward()

    n = tp.fc_a.out_per_rank
    mine = slice(rank * n, (rank + 1) * n)
    diffs = {
        "output": (out_tp - out_ref).abs().max().item(),
        "grad of x (tests f)": (x_tp.grad - x_ref.grad).abs().max().item(),
        "grad of A slice": (tp.fc_a.weight.grad - full.fc_a.weight.grad[mine, :]).abs().max().item(),
        "grad of B slice": (tp.fc_b.weight.grad - full.fc_b.weight.grad[:, mine]).abs().max().item(),
        "grad of B bias": (tp.fc_b.bias.grad - full.fc_b.bias.grad).abs().max().item(),
    }
    worst = max(diffs.values())

    full_params = sum(p.numel() for p in full.parameters())
    my_params = sum(p.numel() for p in tp.parameters())
    if rank == 0:
        print(f"full MLP parameters: {full_params:,} | per rank: {my_params:,} "
              f"({100 * my_params / full_params:.0f}%)")
    dist.barrier()
    print(f"[rank {rank}] owns detectors {rank * n}..{(rank + 1) * n - 1} | "
          + " | ".join(f"{k}: {v:.1e}" for k, v in diffs.items()))
    dist.barrier()
    if rank == 0:
        print("CHECK PASSED" if worst < 1e-10 else "CHECK FAILED")


def main():
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    check_correctness(rank, world)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()