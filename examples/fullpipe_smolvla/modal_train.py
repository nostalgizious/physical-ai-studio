# ruff: file-ignore[missing-copyright-notice, implicit-namespace-package]
"""Train Fullpipe on Modal using the team's W&B secret.

From the hackathon workspace:

    uvx modal run physical-ai-studio/examples/fullpipe_smolvla/modal_train.py::train --smoke
    uvx modal run physical-ai-studio/examples/fullpipe_smolvla/modal_train.py::probe
    uvx modal run --detach physical-ai-studio/examples/fullpipe_smolvla/modal_train.py::train

The input is the extracted LeRobot export in data/fullpipe. Use the call ID printed
at startup to fetch runs/<call-id>/checkpoints/best.ckpt from fullpipe-smolvla-runs.
"""

import subprocess  # ruff: ignore[suspicious-subprocess-import]
from pathlib import Path

import modal

app = modal.App("fullpipe-smolvla")
volume = modal.Volume.from_name("fullpipe-smolvla-runs", create_if_missing=True)
# Studio's CUDA trainer at the checked-out revision d5700783, including its AV1 decoder.
image = (
    modal.Image
    .from_registry(
        "ghcr.io/open-edge-platform/physicalai-trainer-cuda@sha256:6ea79b03a699f216d39ac82405ba7953c5be394a914557c47d5c77c588815371",
        setup_dockerfile_commands=["USER root", "RUN /opt/venv/bin/python -m ensurepip --default-pip"],
    )
    .run_commands("/opt/venv/bin/uv pip install --python /opt/venv/bin/python wandb==0.31.2")
    .env({
        "HF_HOME": "/results/huggingface",
        "WANDB_BASE_URL": "https://api.forge.coreweave.com",
        "WANDB_MODE": "online",
        "OMP_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
    })
)
if modal.is_local():
    here = Path(__file__).resolve().parent
    image = image.add_local_file(here / "train.py", "/recipe/train.py").add_local_dir(
        here.parents[2] / "data/fullpipe",
        "/dataset/fullpipe",
    )


resources = {
    "image": image,
    "cpu": 8,
    "memory": 32768,
    "retries": 0,
    "volumes": {"/results": volume},
    "secrets": [modal.Secret.from_name("wandb")],
}


def _run(lr: float, batch_size: int, *options: str) -> None:
    run_id = modal.current_function_call_id()
    output = Path("/results/runs") / run_id
    print(f"Modal Volume fullpipe-smolvla-runs, directory runs/{run_id}", flush=True)  # ruff: ignore[print]
    command = [
        "/opt/venv/bin/python",
        "/recipe/train.py",
        "--dataset",
        "/dataset/fullpipe",
        "--output",
        str(output),
        "--lr",
        str(lr),
        "--batch-size",
        str(batch_size),
        *options,
    ]
    try:
        subprocess.run(command, check=True)  # ruff: ignore[subprocess-without-shell-equals-true]
    finally:
        volume.commit()


@app.function(**resources, gpu="A100", timeout=8 * 3600)
def train(*, smoke: bool = False, lr: float = 2e-5, batch_size: int = 64) -> None:
    """Use the same training path and W&B project for the one-update smoke and the pilot."""
    _run(lr, batch_size, *(["--smoke"] if smoke else []))


@app.function(**resources, gpu="A100-40GB", timeout=15 * 60)
def probe(batch_size: int = 64) -> None:
    """Check a physical training and validation batch on the 40 GB tier."""
    _run(2e-5, batch_size, "--probe")
