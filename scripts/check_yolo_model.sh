#!/bin/bash
# Check and download YOLO model for Q6A Vision Setup

MODEL_DIR="$HOME/q6a_vision_setup/models"
MODEL_PATH="$MODEL_DIR/yolov8n.pt"
VENV="$HOME/q6a_vision_setup/venv/bin/activate"

echo "=========================================="
echo " YOLO Model Check"
echo "=========================================="
echo ""

# Check if model exists
if [ -f "$MODEL_PATH" ]; then
    SIZE=$(du -h "$MODEL_PATH" | cut -f1)
    echo "[OK] Model found: $MODEL_PATH ($SIZE)"
    echo ""
    echo "Model details:"
    source "$VENV" 2>/dev/null
    python3 -c "
from ultralytics import YOLO
model = YOLO('$MODEL_PATH')
print(f'  Classes: {len(model.names)}')
print(f'  Names: {list(model.names.values())[:10]}...')
" 2>&1
    exit 0
fi

echo "[INFO] Model not found at: $MODEL_PATH"
echo "[INFO] Attempting to download yolov8n.pt..."
echo ""

mkdir -p "$MODEL_DIR"

source "$VENV" 2>/dev/null

# Try to download using ultralytics
python3 << 'PYEOF'
import os
import sys
import shutil

model_path = os.path.expanduser("~/q6a_vision_setup/models/yolov8n.pt")

try:
    from ultralytics import YOLO
    print("[INFO] Loading yolov8n.pt (will download if needed)...")
    model = YOLO("yolov8n.pt")
    
    # ultralytics downloads to current dir or cache
    candidates = [
        "yolov8n.pt",
        os.path.expanduser("~/.cache/ultralytics/yolov8n.pt"),
    ]
    
    for candidate in candidates:
        if os.path.isfile(candidate) and candidate != model_path:
            shutil.copy2(candidate, model_path)
            print(f"[OK] Model copied to {model_path}")
            break
    else:
        # Check if it's already at the right place
        if os.path.isfile(model_path):
            print(f"[OK] Model at {model_path}")
        else:
            print("[WARNING] Model downloaded but location unknown")
            print("[WARNING] Please manually place yolov8n.pt in ~/q6a_vision_setup/models/")
            sys.exit(1)
    
    size = os.path.getsize(model_path)
    print(f"[OK] Model size: {size / 1024 / 1024:.1f} MB")
    print(f"[OK] Classes: {len(model.names)}")
    
except ImportError:
    print("[ERROR] ultralytics not installed")
    print("[ERROR] Run: pip install ultralytics")
    sys.exit(1)
except Exception as e:
    print(f"[ERROR] Download failed: {e}")
    print("[ERROR] Please manually download yolov8n.pt and place it in:")
    print(f"[ERROR]   {model_path}")
    print("[ERROR] Download from: https://github.com/ultralytics/assets/releases")
    sys.exit(1)
PYEOF

echo ""
echo "=========================================="
echo " Check Complete"
echo "=========================================="
