#!/usr/bin/env bash

# Stop on error
set -e

# ======================
# Install an environment
# ======================
source /usr/local/bin/_activate_current_env.sh
micromamba config set use_uv True
micromamba shell init -s zsh

micromamba create -n pymmg -y \
    python=3.12 \
    root=6.34 \
    cuda-compiler \
    cxx-compiler \
    pytorch \
    uv \
    libboost-devel

echo "micromamba activate pymmg" >> ~/.zshrc

micromamba activate pymmg


# ===============
# Fix permissions
# ===============
sudo chown -R pymmg:pymmg /workspaces

# ==================
# Install pre-commit
# ==================
uv pip install --no-cache-dir pre-commit

# ====================
# Configure pre-commit
# ====================
pre-commit install \
  --hook-type commit-msg \
  --hook-type pre-commit \
  --hook-type pre-push
