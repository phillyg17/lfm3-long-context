#!/usr/bin/env bash
# Turnkey RunPod CUDA BF16 bootstrap for LFM3-1.7B long-context study (todo.md Gate B).
# Verifies GPU/Blackwell CUDA BF16 support, installs pinned deps (keeping container torch),
# pulls exact pinned LFM3-1.7B + NVIDIA/RULER commits, verifies checkpoint fingerprint,
# runs all unit tests, and prepares 64K & 128K RULER dev splits.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
git config --global --add safe.directory "$ROOT_DIR" || true

echo "=== 1. GPU & PyTorch CUDA BF16 Verification ==="
nvidia-smi
python3 - <<'PY'
import torch
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA is not available!"
print("gpu:", torch.cuda.get_device_name(0), "capability:", torch.cuda.get_device_capability(0))
x = torch.randn(2, 4, 64, 128, device="cuda", dtype=torch.bfloat16)
y = torch.nn.functional.scaled_dot_product_attention(x, x, x, is_causal=True)
torch.cuda.synchronize()
print("BF16 SDPA smoke OK:", tuple(y.shape), y.dtype)
PY

echo "=== 2. Install Non-Torch Study Dependencies ==="
python3 -m pip install --break-system-packages --upgrade --quiet \
  "transformers>=5.12.1" safetensors scipy numpy matplotlib \
  wonderwords nltk tenacity beautifulsoup4 html2text pyyaml certifi \
  huggingface_hub hf_transfer langdetect

echo "=== 3. Download & Verify Pinned LiquidAI/LFM3-1.7B ==="
export HF_HUB_ENABLE_HF_TRANSFER=1
python3 - <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path.cwd()
sys.path.insert(0, str(root / "src"))
from lfm3_lc.provenance import checkpoint_manifest_hashes

model_dir = root / "models" / "LFM3-1.7B"
model_dir.mkdir(parents=True, exist_ok=True)
snapshot_download(
    repo_id="LiquidAI/LFM3-1.7B",
    revision="f382538cba9c99c6706a608e91c567c7b530b751",
    local_dir=str(model_dir),
)
hashes = checkpoint_manifest_hashes(model_dir)
fp = hashes["checkpoint_fingerprint"]
print("checkpoint_fingerprint:", fp)
assert fp == "877972c76376710f377f06b5", f"Unexpected checkpoint fingerprint: {fp}"
PY

echo "=== 4. Clone Pinned NVIDIA/RULER & Fetch Verified Assets ==="
mkdir -p third_party
if [ ! -d "third_party/RULER/.git" ]; then
  git clone https://github.com/NVIDIA/RULER.git third_party/RULER
fi
git -C third_party/RULER checkout --force db43f92ff634bbce1c33d1fb15858aec4bba509a
python3 scripts/fetch_ruler_assets.py
python3 scripts/fetch_ifeval.py || true

echo "=== 5. Run Full Unit Test Suite ==="
python3 -m unittest discover -s tests -v

echo "=== 6. Prepare Deterministic 64K & 128K RULER Dev Splits (n=20/task) ==="
if [ ! -f "data/ruler/dev_64k/dataset_meta.json" ]; then
  python3 scripts/prepare_ruler_split.py --partition dev --role primary --length 65536 --num-samples 20 --out-dir data/ruler/dev_64k
fi
if [ ! -f "data/ruler/dev_128k/dataset_meta.json" ]; then
  python3 scripts/prepare_ruler_split.py --partition dev --role primary --length 131072 --num-samples 20 --out-dir data/ruler/dev_128k
fi

echo "=== RunPod Bootstrap COMPLETE ==="
echo "Next step (Gate B live timing & parity probe):"
echo "  python3 scripts/run_pilot_smoke.py --device cuda --dtype bfloat16 --lengths 4096 16384 65536 131072 --out-dir results/pilot/cuda_smoke_v1"
