#!/usr/bin/env bash
# One-time environment setup inside WSL (Ubuntu) with miniconda.
#   bash setup_wsl.sh            # creates a new env "satneus"
#   bash setup_wsl.sh myenv      # or installs into an existing env
set -e
ENV=${1:-satneus}
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | grep -qE "^$ENV\s"; then
  conda create -y -n "$ENV" python=3.10
fi
conda activate "$ENV"
# Check that WSL sees the GPU first:  nvidia-smi
# Pick the wheel matching your driver (cu118 / cu121 / cu124 ...). RTX 50 series (sm_120) needs cu128 + torch>=2.7, driver >= 570.
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu ok:', torch.cuda.is_available())"
