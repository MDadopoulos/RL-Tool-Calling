
#!/usr/bin/env bash
set -euo pipefail
uv venv .venv
source .venv/bin/activate
uv sync
echo "Env ready. Remember to install the correct torch build for your CUDA if needed."
