import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 65  # These are the total Unique Characters inside our Input.txt
    sequence_length: int = 64  # Length of Sequence
    n_layers: int = 4  # Number of Tranformers layers
    n_heads: int = 4  # attention heads per layer
    h: int = 128  # Hidden Size
    dropout: float = 0.0


# It's self-attention because tokens attend to their own sequence, and causal because each token can only see the past,
# so the model can't cheat when predicting the next character.
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        # check does the hidden size splits equally amogst the attention heads
        assert cfg.h % cfg.n_heads == 0

        # Getting heads from CFG
        self.n_head = cfg.n_heads

        # Q Matrix - What I'm looking for - "I'm a vowel after 'th', who can help me?"
        self.q = nn.Linear(cfg.h, cfg.h)  #

        # K Matrix - What I contain (how others can find me) - "I'm a 't' at the start of a word"
        self.k = nn.Linear(cfg.h, cfg.h)

        # V Matrix - What I share if someone picks me - "Here's my actual information"
        self.v = nn.Linear(cfg.h, cfg.h)

        # Output Projection
        self.proj = nn.Linear(cfg.h, cfg.h)

        # DropOut
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        # x: (B, T, C) = (32, 64, 128)
        B, T, C = x.shape
        H = self.n_head  # 4 heads
        hs = C // H  # head size: 128 / 4 = 32
        # 1. Make Q, K, V and split each into heads
        #    self.q(x): (B, T, C) → .view(B, T, H, hs) → .transpose(1, 2) → (B, H, T, hs)
        Q = self.q(x).view(B, T, H, hs).transpose(1, 2)  #
        K = self.k(x).view(B, T, H, hs).transpose(1, 2)
        V = self.v(x).view(B, T, H, hs).transpose(1, 2)

        # 2. Scores: how much each token matches every other token
        #    q @ k.transpose(-2, -1): (B, H, T, hs) @ (B, H, hs, T) → (B, H, T, T)
        #    divide by math.sqrt(hs) to keep the numbers from getting too big
        K = K.transpose(2, 3)  # (B, H, hs, T)
        scores = (Q @ K) / math.sqrt(hs)  #  scores shape (B, H, T, T)

        # 3. Causal mask: hide the future
        #    torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1) → True above the diagonal
        #    scores.masked_fill(mask, float("-inf"))
        mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))

        # 4. Softmax over the last dimension → attention weights that sum to 1 per row
        weights = self.drop(F.softmax(scores, dim=-1))  # (B, H, T, T)

        # 5. Mix the values: (B, H, T, T) @ (B, H, T, hs) → (B, H, T, hs)
        y = (weights @ V).transpose(1, 2).reshape(B, T, C)

        # 7. Output projection + dropout → (B, T, C)
        return self.drop(self.proj(y))


# ---------------------------------------------------------------------------
# MLP (feed-forward block)
#
# What it does:
#   Each token "thinks on its own" about what attention gathered for it.
#   Attention = tokens talk to each other. MLP = each token processes alone.
#   It applies the SAME weights to every token, independently.
#
# Input:  (B, T, C) = (32, 64, 128)
#         32 sequences x 64 characters x 128 numbers per character
#         = 2,048 characters, each processed separately.
#
# The 3 steps:
#   1. Expand  (A: 128 -> 512)  Mix each token's 128 numbers 512 different ways.
#                               Think of it as 512 "pattern detectors".
#   2. GELU                     Strong signals stay, weak/negative ones get
#                               squashed toward 0: each detector "fires" or not.
#                               Without GELU, A and B would collapse into one
#                               plain matrix multiply (x @ A @ B = x @ AB),
#                               and the MLP could not learn complex patterns.
#   3. Shrink  (B: 512 -> 128)  Combine the detectors that fired back into
#                               128 numbers: an UPDATE for the token.
#
#   The "4x" is about SIZE (128 -> 512), not multiplying values by 4.
#   The residual (x = x + mlp(...)) lives in Block, not here.
#
# Tiny example (2 numbers per token, expand to 4):
#   x = [1, 2]
#   A -> [3, -1, 2, -1]
#   GELU -> [2.996, -0.159, 1.954, -0.159]   (detectors 1 and 3 fired)
#   B -> [4.950, 1.795]                       (back to 2 numbers)
#
# Facts:
#   - Holds about 2/3 of each layer's weights (8*C^2 of 12*C^2).
#   - A and B start random; training turns them into useful detectors.
#   - PyTorch stores nn.Linear weights FLIPPED: fc_a.weight is (512, 128),
#     because it computes x @ weight.T.
#
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc_a = nn.Linear(cfg.h, 4 * cfg.h)  # A: 128 -> 512 (expand)
        self.fc_b = nn.Linear(4 * cfg.h, cfg.h)  # B: 512 -> 128 (shrink)
        self.drop = nn.Dropout(cfg.dropout)  # avoiding overfitting

    def forward(self, x):  # x:   (B, T, 128)
        h = self.fc_a(x)  # h:   (B, T, 512)  expand
        h = F.gelu(h)  # h:   (B, T, 512)  detectors fire or not
        out = self.fc_b(h)  # out: (B, T, 128)  shrink back
        return self.drop(out)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.h)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.h)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.h)  # Token Embedding
        self.pos_embed = nn.Embedding(cfg.sequence_length, cfg.h)  # Position Embedding
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.h)
        self.head = nn.Linear(cfg.h, cfg.vocab_size, bias=False)

    def forward(self, x, targets=None):
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        x = self.drop(self.token_embed(x) + self.pos_embed(pos))  # token: # (32, 64) → (32, 64, 128) +  (64, 128)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))  # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.sequence_length:])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx
    
    
def count_params(model):
    return sum(p.numel() for p in model.parameters())

if __name__ == "__main__":
    cfg = GPTConfig()
    x = torch.randn(32, 64, cfg.h)
    print("MLP      ", MLP(cfg)(x).shape)                   # (32, 64, 128)
    print("Attention", CausalSelfAttention(cfg)(x).shape)   # (32, 64, 128)
    print("Block    ", Block(cfg)(x).shape)                 # (32, 64, 128)

    idx = torch.randint(0, cfg.vocab_size, (32, 64))         # token ids: 2D
    targets = torch.randint(0, cfg.vocab_size, (32, 64))
    model = GPT(cfg)
    logits, loss = model(idx, targets)
    print("GPT      ", logits.shape, round(loss.item(), 2))  # (32, 64, 65), about 4.2
    print("params   ", count_params(model))                 # 818176
