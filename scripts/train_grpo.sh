# #!/usr/bin/env bash
# set -euo pipefail
# source .venv/bin/activate

# # W&B settings
# export WANDB_PROJECT=${WANDB_PROJECT:-toolcalling-rl}
# export WANDB_RUN_NAME=${WANDB_RUN_NAME:-qwen3-8b-grpo}
# export WANDB_LOG_MODEL=true

# t1r train --config configs/train/grpo_qwen3_8b.yaml



#!/usr/bin/env bash
set -euo pipefail

# Always run from repo root
cd "$(dirname "$0")/.."

# ---- Usage ----
#   bash scripts/train_grpo.sh path/to/config.yaml RUN_NAME
#
# Example:
#   bash scripts/train_grpo.sh configs/train/grpo_qwen3_8b.yaml my_experiment_001

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 /path/to/config.yaml RUN_NAME"
  exit 1
fi

CONFIG="$1"
RUN_NAME="$2"

# Validate config
if [[ ! -f "$CONFIG" ]]; then
  echo "Config file not found: $CONFIG"
  exit 1
fi

# Activate env (expects .venv to exist)
if [[ -f ".venv/bin/activate" ]]; then
  source .venv/bin/activate
else
  echo "Virtual environment not found at .venv/. Please create it first."
  exit 1
fi

# --- Weights & Biases ---
export WANDB_PROJECT="${WANDB_PROJECT:-tooln1-trl}"
export WANDB_RUN_NAME="$RUN_NAME"
export WANDB_LOG_MODEL=true

echo "==> Using config: $CONFIG"
echo "==> WANDB_PROJECT=$WANDB_PROJECT"
echo "==> WANDB_RUN_NAME=$WANDB_RUN_NAME"

# Kick off training
t1r train --config "$CONFIG"