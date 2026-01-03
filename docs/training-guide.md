# Alt-Mercury Training Prep Guide

This document prepares you to scale from the local PoC to real hardware.
It focuses on dataset readiness, training configs, and a launch checklist.

## 1) Dataset Preparation

### Local collection (offline)

Collect code from a local directory (your repo, mirrors, etc.):

```
python poc/collect_code.py \
  --root /path/to/code \
  --out poc/out/collected_code.txt
```

Merge with existing samples:

```
cat poc/out/collected_code.txt poc/out/train.txt > poc/out/train_big.txt
```

### Notes

- Keep licenses and provenance documented.
- Avoid secrets: run a scanner before training.
- Larger datasets dramatically improve output quality.

## 2) Recommended Scales

### Small GPU (single node)

- seq_len: 2K
- model_dim: 1024
- layers: 24
- heads: 16
- steps: 20K-50K
- batch tokens: 1M-4M

### Medium GPU (multi-node)

- seq_len: 4K
- model_dim: 2048-3072
- layers: 32-40
- heads: 24-32
- steps: 100K-200K
- batch tokens: 4M-16M

## 3) Training Checklist

Before training:

- [ ] Data collected and cleaned
- [ ] FIM samples generated
- [ ] Vocabulary fixed
- [ ] Config saved
- [ ] Checkpoint path mounted

During training:

- [ ] Save every 1-2K steps
- [ ] Track loss and eval
- [ ] Monitor GPU utilization

After training:

- [ ] Run FIM eval
- [ ] Run sample prompts
- [ ] Archive configs and metrics

## 4) GPU Launch Templates

### Single-node (A100/H100)

```
python train.py \
  --data /data/train_big.txt \
  --vocab /data/vocab.json \
  --out /ckpt/alt-mercury \
  --seq-len 2048 \
  --batch-size 16 \
  --steps 50000 \
  --model-dim 1024 \
  --layers 24 \
  --heads 16 \
  --mask-mode span \
  --schedule cosine \
  --lr 1e-4 \
  --save-every 2000
```

### Multi-node (scaled)

```

## 5) Dataset Mixing (Base + FIM)

Mix base text with FIM TSV using a ratio:

```
python poc/mix_datasets.py \
  --base /data/train_big.txt \
  --fim /data/fim.tsv \
  --out /data/train_mix.txt \
  --fim-ratio 0.3
```

## 6) Distributed Launch Helper

Generate a torchrun command from a host list:

```
scripts/launch_dist.sh hosts.txt /ckpt/alt-mercury
```
torchrun --nproc_per_node=8 --nnodes=4 --node_rank=0 --master_addr=HOST --master_port=12345 \
  train.py \
  --data /data/train_big.txt \
  --vocab /data/vocab.json \
  --out /ckpt/alt-mercury \
  --seq-len 4096 \
  --batch-size 16 \
  --steps 150000 \
  --model-dim 2048 \
  --layers 36 \
  --heads 32 \
  --mask-mode span \
  --schedule cosine \
  --lr 8e-5 \
  --save-every 2000
```
