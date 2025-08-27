
#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
t1r prep-dataset  --config configs/data/toolcalling.yaml 
