set -euo pipefail
source .venv/Scripts/activate
uv run python -m src.toolcalling_rl.data.raw_data_preprocess
uv run python -m src.toolcalling_rl.data.toolcall_preprocess
echo "Data prepared"