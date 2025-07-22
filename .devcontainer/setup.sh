#!/usr/bin/env bash

# Stop on error
set -e

# ======================
# Install an environment
# ======================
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

# ===============
# Fix permissions
# ===============
sudo chown -R pymmg:pymmg /workspaces

# ==================
# Install pre-commit
# ==================
micromamba run -n pymmg \
  uv tool install pre-commit --with pre-commit-uv --force-reinstall

# ====================
# Configure pre-commit
# ====================
micromamba run -n pymmg pre-commit install \
  --hook-type commit-msg \
  --hook-type pre-commit \
  --hook-type pre-push
