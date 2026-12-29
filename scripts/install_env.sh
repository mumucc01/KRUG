#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ required"'
# Keep an existing compatible CUDA build. Use TORCH_INDEX_URL for another wheel source.
if ! python -c 'import torch; assert torch.__version__.split("+")[0] == "2.7.1" and torch.version.cuda' 2>/dev/null; then
  python -m pip install torch==2.7.1 --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
fi
python -m pip install -r requirements.txt
python -m pip check
python - <<'PY'
import torch
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    print("Training requires a visible BF16-capable CUDA device.")
else:
    print("Visible GPUs", torch.cuda.device_count(), torch.cuda.get_device_name(0))
PY
