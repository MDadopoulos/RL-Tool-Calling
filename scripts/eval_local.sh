#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
t1r eval --dataset data/processed/val.jsonl --ckpt checkpoints/qwen25-7b-grpo
