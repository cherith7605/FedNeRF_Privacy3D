#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/home/csm23r67/FedNeRF_Privacy3D"
SSH_HOST="csm23r67@100.126.0.100"

echo "[1/4] Checking SSH connection to $SSH_HOST"
ssh "$SSH_HOST" "mkdir -p $REPO_DIR"

echo "[2/4] Syncing project files to the remote GPU host"
tar --exclude='.git' \
  --exclude='__pycache__' \
  --exclude='.venv' \
  --exclude='outputs' \
  --exclude='logs' \
  --exclude='runs' \
  --exclude='checkpoints' \
  -czf - . | ssh "$SSH_HOST" "mkdir -p $REPO_DIR && tar -xzf - -C $REPO_DIR"

echo "[3/4] Creating Python environment on the remote host"
ssh "$SSH_HOST" "cd $REPO_DIR && python3 -m venv .venv && . .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt pytest"

echo "[4/4] Running the project on the remote GPU host"
ssh "$SSH_HOST" "cd $REPO_DIR && . .venv/bin/activate && python run_experiment.py"

echo "[5/5] Copying generated results back to this machine"
mkdir -p results outputs/results
scp -r "$SSH_HOST:$REPO_DIR/results/." ./results/
scp -r "$SSH_HOST:$REPO_DIR/outputs/results/." ./outputs/results/
