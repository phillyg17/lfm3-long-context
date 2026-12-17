"""Check one Modal L4 from the CLI or via an authenticated HTTP POST.

Run from the project root with `modal run scripts/modal_gpu_check.py`.
Use `modal serve scripts/modal_gpu_check.py` for a temporary HTTP URL.
This only tests CUDA and BF16 attention. It does not upload study artifacts.
"""

import modal

app = modal.App("lfm3-gpu-check")
base = modal.Image.debian_slim(python_version="3.11")


@app.function(
    image=base.pip_install("torch"),
    gpu="L4",
    max_containers=1,
    min_containers=0,
    scaledown_window=10,
    timeout=120,
)
def check_gpu() -> dict:
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This worker needs CUDA with BF16 support.")

    x = torch.randn(1, 4, 128, 128, device="cuda", dtype=torch.bfloat16)
    y = torch.nn.functional.scaled_dot_product_attention(x, x, x, is_causal=True)
    if y.dtype != torch.bfloat16 or not torch.isfinite(y).all().item():
        raise RuntimeError("BF16 attention failed.")

    return {
        "gpu": torch.cuda.get_device_name(0),
        "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "bf16_attention": True,
    }


@app.local_entrypoint()
def main():
    print(check_gpu.remote())


@app.function(image=base.pip_install("fastapi[standard]"), max_containers=1)
@modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
def gpu_status() -> dict:
    return check_gpu.remote()
