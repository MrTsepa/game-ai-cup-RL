#!/bin/bash
# Cloud training launcher — syncs code, starts training in tmux, disconnects
#
# Usage:
#   ./scripts/cloud_train.sh <config.yaml> [ssh_host]
#   ./scripts/cloud_train.sh status [ssh_host]       # check if training is running
#   ./scripts/cloud_train.sh logs [ssh_host]          # tail training logs
#   ./scripts/cloud_train.sh sync [ssh_host] [run]    # sync results back
#   ./scripts/cloud_train.sh stop [ssh_host]           # kill training
#
# Setup:
#   export CLOUD_HOST=user@your-instance
#   # Or pass as 2nd arg

set -euo pipefail

CMD="${1:?Usage: $0 <config.yaml|status|logs|sync|stop> [ssh_host]}"
HOST="${2:-${CLOUD_HOST:?Set CLOUD_HOST or pass ssh_host as 2nd arg}}"
REMOTE_DIR="~/hf-rl"
SESSION="train"

case "$CMD" in
status)
    ssh "$HOST" "tmux has-session -t $SESSION 2>/dev/null && echo 'RUNNING' || echo 'NOT RUNNING'"
    ;;

logs)
    ssh "$HOST" "tail -50 $REMOTE_DIR/train.log 2>/dev/null || echo 'No logs yet'"
    ;;

sync)
    RUN="${3:?Usage: $0 sync host run_name}"
    echo ">>> Syncing runs/$RUN/ back..."
    rsync -avz --progress "$HOST:$REMOTE_DIR/runs/$RUN/" "runs/$RUN/"
    echo "Done."
    ;;

stop)
    ssh "$HOST" "tmux send-keys -t $SESSION C-c 2>/dev/null; sleep 2; tmux kill-session -t $SESSION 2>/dev/null || true"
    echo "Stopped."
    ;;

*)
    # It's a config file — run training
    CONFIG="$CMD"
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

    # Sync code
    echo ">>> Syncing code..."
    rsync -az \
        --exclude '.venv/' \
        --exclude 'runs/' \
        --exclude '__pycache__/' \
        --exclude '*.pyc' \
        --exclude '.git/' \
        --exclude 'replays/' \
        --exclude '*.dylib' \
        --exclude '*.so' \
        --exclude 'wandb/' \
        ./ "$HOST:$REMOTE_DIR/"

    # Sync checkpoint if resume_from is set
    RESUME=$(grep "^resume_from:" "$CONFIG" | awk '{print $2}' || true)
    if [ -n "$RESUME" ]; then
        for ext in ".zip" ""; do
            if [ -f "${RESUME}${ext}" ]; then
                echo ">>> Syncing checkpoint: ${RESUME}${ext}"
                ssh "$HOST" "mkdir -p $REMOTE_DIR/$(dirname $RESUME)"
                rsync -az --progress "${RESUME}${ext}" "$HOST:$REMOTE_DIR/${RESUME}${ext}"
                break
            fi
        done
    fi

    # Sync replay caches if they exist
    if ls replays/collected/round1/*/.cache_*.npz 1>/dev/null 2>&1; then
        echo ">>> Syncing replay caches..."
        rsync -az --include='*/' --include='.cache_*.npz' --include='*.replay' --include='*.json' --exclude='*' \
            replays/collected/ "$HOST:$REMOTE_DIR/replays/collected/"
    fi

    # Start training in tmux
    echo ">>> Starting training in tmux session '$SESSION'..."
    ssh "$HOST" bash -l << REMOTE
        set -e
        cd $REMOTE_DIR

        # Install uv if needed
        if ! command -v uv &>/dev/null; then
            curl -LsSf https://astral.sh/uv/install.sh | sh
            export PATH="\$HOME/.local/bin:\$PATH"
        fi

        # Install deps
        uv sync --quiet 2>&1 | tail -1

        # Build C++ opponents
        cd gaic_rl/opponents && make 2>&1 && cd ../..

        # Kill old session if exists
        tmux kill-session -t $SESSION 2>/dev/null || true

        # Start training in tmux (auto-shutdown after completion)
        tmux new-session -d -s $SESSION \
            "cd $REMOTE_DIR && uv run python -m gaic_rl.training.runner $CONFIG 2>&1 | tee train.log; echo 'TRAINING_COMPLETE' >> train.log; echo 'Training done. Sync results then instance will shut down in 5 min...'; sleep 300; sudo shutdown -h now"

        echo "Training started! Monitor with:"
        echo "  wandb: check your dashboard"
        echo "  logs:  ./scripts/cloud_train.sh logs"
        echo "  sync:  ./scripts/cloud_train.sh sync $RUN_NAME"
REMOTE

    echo ""
    echo "=== Training launched! ==="
    echo "Check wandb dashboard or: ./scripts/cloud_train.sh logs"
    echo "Sync results:             ./scripts/cloud_train.sh sync $RUN_NAME"
    echo "Stop training:            ./scripts/cloud_train.sh stop"
    ;;
esac
