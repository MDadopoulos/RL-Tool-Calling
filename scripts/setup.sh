
#!/usr/bin/env bash
uv venv --system-site-packages .venv
source .venv/bin/activate
uv sync
echo "Env ready"
