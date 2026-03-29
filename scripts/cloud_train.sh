#!/bin/bash
# Cloud training launcher — syncs code + runs training on a remote GPU instance
#
# Usage:
#   ./scripts/cloud_train.sh <config.yaml> [ssh_host]
#
# Examples:
#   ./scripts/cloud_train.sh configs/exp24_vs_s3.yaml user@vast-instance
#   ./scripts/cloud_train.sh configs/exp24_vs_s3.yaml runpod
#
# Prerequisites:
#   - SSH access to the remote host (key-based auth recommended)
#   - Set WANDB_API_KEY env var for wandb logging
#   - Set CLOUD_HOST env var as default (or pass as arg)
#
# The script:
#   1. Rsyncs the project to the remote host
#   2. Installs dependencies (uv sync)
#   3. Builds C++ opponents
#   4. Runs training with wandb logging
#   5. Syncs checkpoints back when done

set -euo pipefail

CONFIG="${1:?Usage: $0 <config.yaml> [ssh_host]}"
HOST="${2:-${CLOUD_HOST:?Set CLOUD_HOST or pass ssh_host as 2nd arg}}"
REMOTE_DIR="~/hf-rl"
PROJECT_NAME="gaic-rl"

# Validate config exists locally
if [ ! -f "$CONFIG" ]; then
    echo "Error: Config file not found: $CONFIG"
    exit 1
fi

RUN_NAME=$(grep "^run:" "$CONFIG" | awk '{print $2}')
echo "=== Cloud Training ==="
echo "Config: $CONFIG"
echo "Run:    $RUN_NAME"
echo "Host:   $HOST"
echo ""

# 1. Sync code (exclude large/generated files)
echo ">>> Syncing code to $HOST..."
rsync -avz --progress \
    --exclude '.venv/' \
    --exclude 'runs/' \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --exclude '.git/' \
    --exclude 'replays/' \
    --exclude '*.dylib' \
    --exclude '*.so' \
    --exclude 'obs_modes.png' \
    ./ "$HOST:$REMOTE_DIR/"

# 2. Sync model checkpoint if resume_from is set
RESUME=$(grep "^resume_from:" "$CONFIG" | awk '{print $2}' || true)
if [ -n "$RESUME" ] && [ -f "${RESUME}.zip" ]; then
    echo ">>> Syncing checkpoint: ${RESUME}.zip"
    rsync -avz --progress "${RESUME}.zip" "$HOST:$REMOTE_DIR/${RESUME}.zip"
elif [ -n "$RESUME" ] && [ -f "$RESUME" ]; then
    echo ">>> Syncing checkpoint: $RESUME"
    rsync -avz --progress "$RESUME" "$HOST:$REMOTE_DIR/$RESUME"
fi

# 3. Run setup + training on remote
echo ">>> Starting remote training..."
ssh -t "$HOST" bash -l << REMOTE_SCRIPT
    set -euo pipefail
    cd $REMOTE_DIR

    # Install uv if needed
    if ! command -v uv &>/dev/null; then
        echo "Installing uv..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="\$HOME/.local/bin:\$PATH"
    fi

    # Install deps
    echo ">>> Installing dependencies..."
    uv sync --quiet

    # Build C++ opponents
    echo ">>> Building C++ opponents..."
    cd gaic_rl/opponents && make && cd ../..

    # Run training with wandb
    echo ">>> Starting training: $CONFIG"
    WANDB_PROJECT=$PROJECT_NAME \
    ${WANDB_API_KEY:+WANDB_API_KEY=$WANDB_API_KEY} \
    uv run python -m gaic_rl.training.runner $CONFIG

    echo ">>> Training complete!"
REMOTE_SCRIPT

# 4. Sync results back
echo ">>> Syncing results back..."
rsync -avz --progress \
    "$HOST:$REMOTE_DIR/runs/$RUN_NAME/" \
    "runs/$RUN_NAME/"

echo "=== Done! Results in runs/$RUN_NAME/ ==="
