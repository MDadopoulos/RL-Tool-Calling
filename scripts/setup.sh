
#!/usr/bin/env bash
set -euo pipefail
uv venv --system-site-packages .venv
source .venv/bin/activate
uv sync
echo "Env ready"
