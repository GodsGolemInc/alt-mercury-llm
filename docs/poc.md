# Alt-Mercury PoC (MacBook Air M2 24GB)

Goal: run a tiny diffusion-style LLM proof of concept on a laptop.
This validates the "parallel refine -> converge" behavior and basic code completion.

## What this PoC does

- Character-level tokenizer (no external dependencies beyond PyTorch).
- Tiny bidirectional Transformer encoder.
- Mask-based discrete diffusion (mask tokens at random per step).
- Coarse-to-fine inference loop.

## Requirements

- Python 3.10+
- PyTorch with MPS support (recommended)

```
python -c "import torch; print(torch.backends.mps.is_available())"
```

## Setup

From the repo root:

```
python -m venv .venv
source .venv/bin/activate
pip install torch numpy
```

## 1) Prepare data and vocab

```
python poc/prepare_data.py \
  --input poc/data/sample_code.txt \
  --out poc/out
```

This writes:

- `poc/out/vocab.json`
- `poc/out/train.txt`

## Optional: Expand dataset (local code collection)

```
python poc/collect_code.py \
  --root /path/to/code \
  --out poc/out/collected_code.txt
```

Merge with existing samples:

```
cat poc/out/collected_code.txt poc/out/train.txt > poc/out/train_big.txt
```

## 2) Train a tiny model

```
python poc/train.py \
  --data poc/out/train.txt \
  --vocab poc/out/vocab.json \
  --out poc/out \
  --seq-len 128 \
  --batch-size 4 \
  --steps 50 \
  --model-dim 128 \
  --layers 2 \
  --heads 2
```

This writes:

- `poc/out/model.pt`
- `poc/out/config.json`

## Optional: Build FIM data

This generates `poc/out/fim.tsv` with prefix/middle/suffix samples.

```
python poc/make_fim.py \
  --input poc/out/train.txt \
  --out poc/out/fim.tsv \
  --min-len 128 \
  --max-len 512 \
  --samples 10000
```

To train with FIM-like behavior, use span masking:

```
python poc/train.py \
  --data poc/out/train.txt \
  --vocab poc/out/vocab.json \
  --out poc/out \
  --seq-len 128 \
  --batch-size 4 \
  --steps 50 \
  --model-dim 128 \
  --layers 2 \
  --heads 2 \
  --mask-mode span
```

To evaluate FIM:

```
python poc/eval_fim.py \
  --vocab poc/out/vocab.json \
  --model poc/out/model.pt \
  --fim poc/out/fim.tsv \
  --steps 8 \
  --limit 100
```

## 3) Run inference

Simple completion:

```
python poc/infer.py \
  --vocab poc/out/vocab.json \
  --model poc/out/model.pt \
  --prompt "def add(a, b):\n    " \
  --target-len 32 \
  --steps 12
```

Fill-in-the-middle:

```
python poc/infer.py \
  --vocab poc/out/vocab.json \
  --model poc/out/model.pt \
  --prefix "def add(a, b):\n" \
  --suffix "\nprint(add(2, 3))" \
  --target-len 32 \
  --steps 12
```

## Notes and limits

- This is a tiny model; quality will be noisy.
- The goal is to confirm the refinement loop and convergence behavior.
- Increase `steps` for quality, reduce for speed.
- Ensure `len(prompt) + target_len + len(suffix)` fits within `seq_len`.
- For prompts with newlines, use shell quoting like: `--prompt $'line1\nline2'`.

## Optional: Web UI (progressive diffusion)

```
python poc/web_server.py \
  --model poc/out/model.pt \
  --vocab poc/out/vocab.json \
  --port 8080
```

Then open: http://127.0.0.1:8080

Tip: Enable "Show mask placeholders" to see progressive refinement.
Tip: Lower "Fill per step (%)" (e.g., 10-25%) for slower, clearer refinement.
Tip: Mask placeholders render in gray to show unconfirmed regions.
Tip: Try "Display mode" for different progressive effects (mask, scramble, blur).
Tip: Use "Pin text" + "Pin offset" to lock a phrase into the generated region.

## Fast UI (no visual effects)

Open: http://127.0.0.1:8080/fast

## Recommended MacBook Air M2 Settings (balanced)

These run in minutes to a few hours and should show clearer convergence.

**Config A (fast, 5-15 min)**
```
python poc/train.py \
  --data poc/out/train.txt \
  --vocab poc/out/vocab.json \
  --out poc/out \
  --seq-len 128 \
  --batch-size 4 \
  --steps 300 \
  --model-dim 192 \
  --layers 4 \
  --heads 4 \
  --mask-mode span
```

**Config B (balanced, 30-90 min)**
```
python poc/train.py \
  --data poc/out/train.txt \
  --vocab poc/out/vocab.json \
  --out poc/out \
  --seq-len 256 \
  --batch-size 4 \
  --steps 800 \
  --model-dim 256 \
  --layers 6 \
  --heads 8 \
  --mask-mode span
```

## Production-ish Template (GPU)

**Single-node A100/H100 (starter)**
```
python train.py \
  --data /data/train.txt \
  --vocab /data/vocab.json \
  --out /ckpt/alt-mercury \
  --seq-len 2048 \
  --batch-size 16 \
  --steps 20000 \
  --model-dim 1024 \
  --layers 24 \
  --heads 16 \
  --mask-mode span \
  --schedule cosine \
  --lr 1e-4
```

**Multi-node (scaled)**
- Increase `model-dim` to 2048-4096 and `layers` to 32-48.
- Increase `seq-len` to 4K-8K.
- Use batch tokens 4M-16M per step.
- Train for 100K-300K steps depending on data size.

## Run Log Template (MacBook Air M2)

Use this to record local PoC runs:

```
## Run Info
- Date:
- Device: MacBook Air M2 24GB
- Config: A / B / Custom
- seq_len:
- model_dim:
- layers:
- heads:
- steps:
- batch_size:
- mask_mode:
- schedule:

## Timing
- Train wall time:
- Eval wall time:

## Results
- FIM exact_match:
- FIM char_accuracy:
- Sample completion:
  - Prompt:
  - Output:
```

## GPU Training Notes (Production)

### Distributed training

- Use data parallel + activation checkpointing.
- For 8-16 GPUs, start with DDP.
- For 32+ GPUs, use FSDP/ZeRO to reduce memory.

### Mixed precision

- Use bf16 for H100/A100 if stable.
- Keep layer norm in fp32 if needed for stability.

### Checkpointing

- Save every 1-2K steps.
- Keep rolling window of last 3-5 checkpoints.

### Evaluation cadence

- Run mini benchmarks every 2-5K steps.
- Full benchmarks at major milestones (50K/100K/200K).
