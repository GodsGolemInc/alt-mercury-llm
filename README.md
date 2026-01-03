# Alt-Mercury

Diffusion LLM for code completion and editing.

## Overview

Alt-Mercury is an alternative implementation of diffusion-based language models optimized for code tasks:
- **Fill-in-the-Middle (FIM)**: Complete code between prefix and suffix
- **Code completion**: Generate code continuations
- **Parallel generation**: Coarse-to-fine refinement for faster inference

## Quick Start

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch numpy
```

### Prepare Data

```bash
python src/data_processing/prepare_data.py \
  --input src/sample_data/sample_code.txt \
  --out src/out
```

### Train

```bash
python src/core/train.py \
  --data src/out/train.txt \
  --vocab src/out/vocab.json \
  --out src/out \
  --seq-len 128 \
  --batch-size 4 \
  --steps 300 \
  --model-dim 192 \
  --layers 4 \
  --heads 4
```

### Inference

```bash
python src/core/infer.py \
  --vocab src/out/vocab.json \
  --model src/out/model.pt \
  --prompt "def add(a, b):\n    " \
  --target-len 32 \
  --steps 12
```

### Web UI

```bash
python src/serving/web_server.py \
  --model src/out/model.pt \
  --vocab src/out/vocab.json \
  --port 8080
```

Open http://127.0.0.1:8080

## Project Structure

```
alt-mercury/
├── src/                        # Source code
│   ├── core/                   # Core training and inference
│   │   ├── train.py            # Training loop
│   │   ├── infer.py            # Inference engine
│   │   └── utils.py            # Shared utilities
│   ├── data_processing/        # Data processing
│   │   ├── prepare_data.py     # Data preparation
│   │   ├── collect_code.py     # Code collection
│   │   ├── make_fim.py         # FIM sample generation
│   │   └── mix_datasets.py     # Dataset mixing
│   ├── eval/                   # Evaluation
│   │   └── eval_fim.py         # FIM evaluation
│   ├── serving/                # Web serving
│   │   ├── web_server.py       # HTTP server
│   │   └── web/                # Frontend assets
│   ├── sample_data/            # Sample training data
│   └── out/                    # Generated outputs (gitignored)
├── tests/                      # Test cases
├── scripts/                    # Utility scripts
├── docs/                       # Documentation
└── build/                      # Build artifacts
```

## Documentation

- [Design Document](docs/design.md) - Architecture and technical details
- [Training Guide](docs/training-guide.md) - Scaling to production
- [PoC Guide](docs/poc.md) - Local development setup
- [Coverage Comparison](docs/coverage-comparison.md) - Test coverage analysis

## Key Features

### Mask-based Discrete Diffusion
- Forward process: mask tokens at random
- Reverse process: predict original tokens
- Coarse-to-fine: freeze high-confidence tokens

### Training Options
- `--mask-mode uniform|span` - Masking strategy
- `--schedule linear|cosine` - Noise schedule
- `--model-dim`, `--layers`, `--heads` - Model size

### Inference Options
- `--steps` - Number of diffusion steps (8-16 typical)
- `--temperature` - Sampling temperature
- `--prefix`, `--suffix` - FIM mode

## Requirements

- Python 3.10+
- PyTorch (MPS/CUDA/CPU)
- NumPy

## License

See LICENSE file.
