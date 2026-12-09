"""Step 0: train the tiny GPT on ONE process. This is the reference everything else is checked against.

Run:  python step0_single.py
"""
import time

import torch

from data import get_batch, load_data
from model import GPT, GPTConfig, count_params

STEPS = 300
BATCH_SIZE = 32
LR = 1e-3


def main():
    torch.manual_seed(1337)
    d = load_data()
    cfg = GPTConfig(vocab_size=d["vocab_size"])
    model = GPT(cfg)
    print(f"parameters: {count_params(model):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(1000)

    t0 = time.time()
    for step in range(STEPS + 1):
        x, y = get_batch(d["train"], BATCH_SIZE, cfg.sequence_length, gen)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print(f"step {step:4d} | train loss {loss.item():.3f} | {time.time() - t0:.1f}s")

    model.eval()
    with torch.no_grad():
        vx, vy = get_batch(d["val"], 64, cfg.sequence_length, torch.Generator().manual_seed(0))
        _, vloss = model(vx, vy)
    print(f"val loss {vloss.item():.3f}")
    sample = model.generate(torch.tensor([d["encode"]("ROMEO:")]), 200)[0].tolist()
    print("\n--- sample ---\n" + d["decode"](sample))


if __name__ == "__main__":
    main()