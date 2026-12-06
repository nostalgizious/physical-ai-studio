#!/usr/bin/env bash
# One-time setup on the rig laptop: the planner's packages in the arm's environment
# (.venv-duplo) and a separate environment for the anomaly detector (.venv-detector).
set -euo pipefail
studio=$(git -C "$(dirname -- "$0")" rev-parse --show-toplevel)
cd "$studio"
[ -x .venv-duplo/bin/python ] || { echo ".venv-duplo is missing: create the arm's environment first (DEPLOY.md)"; exit 1; }
uv pip install --python .venv-duplo/bin/python mujoco==3.10.0 scipy defusedxml
[ -x .venv-detector/bin/python ] || uv venv .venv-detector --python 3.12
uv pip install --python .venv-detector/bin/python torch==2.15.0 torchvision==0.29.2 \
    --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-detector/bin/python "anomalib[core]==2.7.1" ultralytics==8.4.220 opencv-python-headless
.venv-detector/bin/python -c "from anomalib.models.image.patchcore.torch_model import PatchcoreModel; import ultralytics, cv2; print('detector environment ready')"
