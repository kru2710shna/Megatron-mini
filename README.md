# Megatron-mini

Megatron-style parallelism built from scratch in plain PyTorch, to understand how
large language models are trained across many GPUs. One technique at a time:
data parallelism, tensor parallelism, then pipeline parallelism.

Everything runs on a laptop CPU. Each "GPU" is a separate process, and the
processes talk to each other with PyTorch's `gloo` backend. On real GPUs the
same code runs with `nccl`.

## The rule for every step

Every parallel version is checked against a normal, single-process version.
If the outputs and gradients match, the parallel version is correct.
Megatron's own tests work the same way.

## Progress

| Step | File | What it builds | Paper | Status |
| --- | --- | --- | --- | --- |
| Data | `data.py` | TinyShakespeare, character level (65 tokens) | | Done |
| Model | `model.py` | A tiny GPT from scratch (818,176 parameters) | | Done |
| 0 | `step0_single.py` | Single-process training: the reference | | Done |
| 1 | `step1_data_parallel.py` | Full model per process, gradients averaged with `all_reduce` | [1808.01371](https://arxiv.org/abs/1808.01371) | Done |
| 2 | `step2_tensor_parallel.py` | Column- and row-parallel linear layers, the `f` and `g` operators, a tensor-parallel MLP | [1909.08053](https://arxiv.org/abs/1909.08053) | In progress |
| 3 | `step3_parallel_attention.py` | Attention split by heads; output projection split by rows | [1909.08053](https://arxiv.org/abs/1909.08053) | Planned |
| 4 | `step4_pipeline.py` | Layers split across processes; GPipe schedule, then 1F1B | [2104.04473](https://arxiv.org/abs/2104.04473) | Planned |
| 5 | `step5_bubble.py` | Measure the pipeline bubble and compare with theory | [2104.04473](https://arxiv.org/abs/2104.04473) | Planned |
| 6 | `step6_2d_parallel.py` | Tensor + data parallelism combined, using process groups | [2104.04473](https://arxiv.org/abs/2104.04473) | Planned |

## Setup (macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy
curl -O https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

## Running

**Model shape checks**

```bash
python model.py
```

**Step 0: single process (the reference)**

```bash
python step0_single.py
```

**Step 1: data parallelism with 4 processes**

```bash
OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo0 torchrun --standalone --local-addr=127.0.0.1 --nproc_per_node=4 step1_data_parallel.py
```

What the extra settings do:

- `OMP_NUM_THREADS=1`: one CPU thread per process, so the 4 processes don't fight over cores
- `GLOO_SOCKET_IFNAME=lo0`: processes talk over the Mac's internal loopback connection
- `--standalone --local-addr=127.0.0.1`: all processes meet on this machine. Without it, `torchrun` can hang on some networks while trying to look up the Mac's network name

A shortcut for your shell:

```bash
alias trun='OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo0 torchrun --standalone --local-addr=127.0.0.1'
trun --nproc_per_node=4 step1_data_parallel.py
```

## The model

A GPT-2 style transformer: token and position embeddings, 4 Pre-LN blocks
(causal self-attention + MLP, each with a residual connection), a final
LayerNorm and an output head.

| Setting | Value |
| --- | --- |
| `vocab_size` | 65 |
| `sequence_length` | 64 |
| `n_layers` | 4 |
| `n_heads` | 4 |
| `h` (hidden size) | 128 |
| Parameters | 818,176 |

Q, K and V are separate linear layers, and the MLP's layers are named `fc_a`
and `fc_b` (the paper's matrices A and B), so they can be split the way
Megatron-LM splits them.

## Results so far

**Step 0: single process**

| Metric | Value |
| --- | --- |
| Train loss (step 0 → 300) | 4.402 → 2.173 |
| Validation loss | 2.182 |

**Step 1: data parallelism (4 processes, global batch 32 = 4 × 8)**

| Check | Result |
| --- | --- |
| Max gradient difference vs single process (float64) | 7.63e-17 |
| Weights identical on all ranks after training | True |
| Validation loss | 2.180 (same quality as step 0) |

**A lesson in communication cost**

| Version | Time for 300 steps |
| --- | --- |
| Step 0, 1 process, 1 thread | 21.1 s |
| Step 1, one `all_reduce` per weight tensor (69 per step) | 64.8 s |
| Step 1, all gradients flattened into one `all_reduce` | 19.7 s |

Sending 69 small messages per step made data parallelism 3x slower than a single
process. Packing all gradients into one tensor and sending a single message
gave identical results in less than a third of the time. This is the idea
behind gradient bucketing in PyTorch DDP: fewer, larger messages.

On one laptop CPU, data parallelism can't give a large speedup, because the
processes share the same cores. Its job here is to prove the code is correct;
the speedup comes when each process has its own GPU.

## Moving to GPUs

Everything is currently tested on CPU. To run on GPUs:

```python
dist.init_process_group("nccl")                 # instead of "gloo"
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)               # one GPU per process
model = GPT(cfg).cuda()                         # model on the GPU
x, y = x.cuda(), y.cuda()                       # data on the GPU
```

and launch with plain `torchrun --nproc_per_node=<number of GPUs>`.
GPU runs will follow once the remaining steps are in place.

## Project structure

```
Megatron-mini/
├── data.py                   # TinyShakespeare loader and batching
├── model.py                  # tiny GPT + shape checks
├── step0_single.py           # single-process training (reference)
├── step1_data_parallel.py    # data parallelism
└── .gitignore
```

## Papers

1. Puri, Kirby, Yakovenko, Catanzaro. *Large Scale Language Modeling: Converging on 40GB of Text in Four Hours.* 2018. [arXiv:1808.01371](https://arxiv.org/abs/1808.01371)
2. Shoeybi, Patwary, Puri, LeGresley, Casper, Catanzaro. *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism.* 2019. [arXiv:1909.08053](https://arxiv.org/abs/1909.08053)
3. Narayanan et al. *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM.* 2021. [arXiv:2104.04473](https://arxiv.org/abs/2104.04473)

## Credits

The tiny GPT follows the design taught in Andrej Karpathy's
*Neural Networks: Zero to Hero* series and his nanoGPT repository, and uses
his TinyShakespeare dataset from char-rnn. It remains one of the best ways to
revise how a GPT works from first principles.
