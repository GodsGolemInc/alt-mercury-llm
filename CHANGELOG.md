# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.5] - 2026-01-03

### Documentation

- Add comprehensive README with quick start guide
- Move design documents to docs/ directory
- Add training guide and PoC documentation
- Add coverage comparison documentation

## [0.0.4] - 2026-01-03

### Added

- FIM evaluation module (`eval/eval_fim.py`)
- Test suite with 20 test cases
- Coverage comparison scripts

## [0.0.3] - 2026-01-03

### Added

- Web server for inference API (`serving/web_server.py`)
- Progressive diffusion UI (`serving/web/index.html`)
- Fast inference UI (`serving/web/fast.html`)
- Inference engine with coarse-to-fine generation (`core/infer.py`)

## [0.0.2] - 2026-01-03

### Added

- Data preparation pipeline (`data_processing/prepare_data.py`)
- Code collection utility (`data_processing/collect_code.py`)
- FIM sample generator (`data_processing/make_fim.py`)
- Dataset mixing utility (`data_processing/mix_datasets.py`)

## [0.0.1] - 2026-01-03

### Added

- Initial project structure with MECE organization
- Core training module with discrete diffusion (`core/train.py`)
- Utility functions for tokenization (`core/utils.py`)
- Sample training data
- Project configuration (.gitignore)
