#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: scripts/launch_dist.sh HOSTS_FILE OUT_DIR"
  exit 1
fi

HOSTS_FILE="$1"
OUT_DIR="$2"

MASTER_ADDR=$(head -n 1 "$HOSTS_FILE")
MASTER_PORT=${MASTER_PORT:-12345}
NNODES=$(wc -l < "$HOSTS_FILE" | tr -d ' ')

echo "Master: $MASTER_ADDR"
echo "Nodes: $NNODES"

cat <<EOF
torchrun --nproc_per_node=8 --nnodes=$NNODES --node_rank=RANK --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \\
  train.py \\
  --data /data/train_mix.txt \\
  --vocab /data/vocab.json \\
  --out $OUT_DIR \\
  --seq-len 4096 \\
  --batch-size 16 \\
  --steps 150000 \\
  --model-dim 2048 \\
  --layers 36 \\
  --heads 32 \\
  --mask-mode span \\
  --schedule cosine \\
  --lr 8e-5 \\
  --save-every 2000
EOF
