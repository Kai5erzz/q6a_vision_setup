#!/bin/bash
# Activate Q6A Vision Python virtual environment
# Usage: source ~/q6a_vision_setup/scripts/activate_env.sh

VENV_PATH="$HOME/q6a_vision_setup/venv"

if [ ! -d "$VENV_PATH" ]; then
    echo "[ERROR] Virtual environment not found at: $VENV_PATH"
    echo "[INFO] Create it with: python3 -m venv $VENV_PATH"
    return 1 2>/dev/null || exit 1
fi

source "$VENV_PATH/bin/activate"
echo "[OK] Q6A Vision venv activated: $(python3 --version)"
echo "[INFO] Python: $(which python3)"
