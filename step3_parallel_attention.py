"""Step 3: tensor-parallel attention (Megatron-LM, Section 3, Figure 3b).

Each rank owns WHOLE attention heads: Q, K and V are split by columns
(ColumnParallelLinear), attention runs locally per head, and the output
projection is split by rows (RowParallelLinear), followed by one all-reduce.

Run:  OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo0 torchrun --standalone --local-addr=127.0.0.1 --nproc_per_node=4 step3_parallel_attention.py
"""
import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from model import CausalSelfAttention, GPTConfig
from step2_tensor_parallel import ColumnParallelLinear, RowParallelLinear


class TensorParallelAttention(nn.Module):
    def __init__(self, cfg, world):
        super().__init__()
        assert cfg.n_heads % world == 0, "number of heads must divide by the number of ranks"
        self.heads_per_rank = cfg.n_heads // world          # 4 heads / 4 ranks = 1
        self.hs = cfg.h // cfg.n_heads                       # 128 / 4 = 32 numbers per head
        self.q = ColumnParallelLinear(cfg.h, cfg.h, world)   # my heads' columns of Q
        self.k = ColumnParallelLinear(cfg.h, cfg.h, world)   # my heads' columns of K
        self.v = ColumnParallelLinear(cfg.h, cfg.h, world)   # my heads' columns of V
        self.proj = RowParallelLinear(cfg.h, cfg.h, world)   # my heads' rows of the output projection
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):                                    # x: (B, T, 128), same on every rank
        B, T, _ = x.shape
        H, hs = self.heads_per_rank, self.hs                 # MY heads only
        q = self.q(x).view(B, T, H, hs).transpose(1, 2)      # (B, H_mine, T, hs)
        k = self.k(x).view(B, T, H, hs).transpose(1, 2)
        v = self.v(x).view(B, T, H, hs).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hs)   # (B, H_mine, T, T)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        weights = self.drop(F.softmax(scores, dim=-1))       # softmax per head: fully local

        y = (weights @ v).transpose(1, 2).reshape(B, T, H * hs)   # (B, T, 32) my heads glued
        return self.drop(self.proj(y))                       # (B, T, 128) full output on every rank

    @torch.no_grad()
    def load_from_full(self, full_attn, rank):
        n = self.heads_per_rank * self.hs                    # columns owned by this rank
        mine = slice(rank * n, (rank + 1) * n)               # head j lives in columns j*hs .. (j+1)*hs
        for name in ("q", "k", "v"):
            getattr(self, name).weight.copy_(getattr(full_attn, name).weight[mine, :])
            getattr(self, name).bias.copy_(getattr(full_attn, name).bias[mine])
        self.proj.weight.copy_(full_attn.proj.weight[:, mine])
        self.proj.bias.copy_(full_attn.proj.bias)


def check_correctness(rank, world):
    cfg = GPTConfig()
    torch.manual_seed(0)
    full = CausalSelfAttention(cfg).double()                 # reference: your normal attention
    tp = TensorParallelAttention(cfg, world).double()
    tp.load_from_full(full, rank)

    g = torch.Generator().manual_seed(123)                   # SAME input on every rank
    x = torch.randn(4, 16, cfg.h, generator=g, dtype=torch.float64)
    target = torch.randn(4, 16, cfg.h, generator=g, dtype=torch.float64)
    x_ref, x_tp = x.clone().requires_grad_(), x.clone().requires_grad_()

    out_ref, out_tp = full(x_ref), tp(x_tp)
    (out_ref * target).sum().backward()
    (out_tp * target).sum().backward()

    n = tp.heads_per_rank * tp.hs
    mine = slice(rank * n, (rank + 1) * n)
    diffs = {
        "output": (out_tp - out_ref).abs().max().item(),
        "grad of x": (x_tp.grad - x_ref.grad).abs().max().item(),
        "grad of Q/K/V slices": max(
            (getattr(tp, m).weight.grad - getattr(full, m).weight.grad[mine, :]).abs().max().item()
            for m in ("q", "k", "v")),
        "grad of proj slice": (tp.proj.weight.grad - full.proj.weight.grad[:, mine]).abs().max().item(),
    }
    worst = max(diffs.values())

    full_params = sum(p.numel() for p in full.parameters())
    my_params = sum(p.numel() for p in tp.parameters())
    if rank == 0:
        print(f"full attention parameters: {full_params:,} | per rank: {my_params:,} "
              f"({100 * my_params / full_params:.0f}%)")
    dist.barrier()
    first = rank * tp.heads_per_rank
    print(f"[rank {rank}] owns heads {first}..{first + tp.heads_per_rank - 1} | "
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