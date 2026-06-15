#!/bin/bash
# Vision Environment Check Script for Q6A Vision Setup

LOG_DIR="$HOME/q6a_vision_setup/logs"
LOG_FILE="$LOG_DIR/vision_env_checks.txt"
VENV="$HOME/q6a_vision_setup/venv/bin/activate"
mkdir -p "$LOG_DIR"

{
echo "=========================================="
echo " Q6A Vision Environment Check"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# 1. Python Package Versions
echo "=== 1. Python Package Versions ==="
source "$VENV" 2>/dev/null
python3 -c "
packages = ['opencv-python', 'numpy', 'scipy', 'scikit-image', 'Pillow', 
            'flask', 'flask-cors', 'imutils', 'onnx', 'onnxruntime', 
            'ultralytics', 'pupil-apriltags', 'qrcode', 'pyzbar']
for pkg in packages:
    try:
        if pkg == 'opencv-python':
            import cv2; print(f'  {pkg}: {cv2.__version__}')
        elif pkg == 'Pillow':
            import PIL; print(f'  {pkg}: {PIL.__version__}')
        elif pkg == 'scikit-image':
            import skimage; print(f'  {pkg}: {skimage.__version__}')
        elif pkg == 'flask-cors':
            import flask_cors; print(f'  {pkg}: {flask_cors.__version__}')
        elif pkg == 'pupil-apriltags':
            import pupil_apriltags; print(f'  {pkg}: {pupil_apriltags.__version__}')
        else:
            mod = __import__(pkg.replace('-', '_'))
            print(f'  {pkg}: {getattr(mod, \"__version__\", \"installed\")}')
    except Exception as e:
        print(f'  {pkg}: FAILED - {e}')
" 2>&1
echo ""

# 2. OpenCV Check
echo "=== 2. OpenCV Check ==="
python3 -c "
import cv2
print(f'  Version: {cv2.__version__}')
print(f'  Build: {cv2.getBuildInformation()[:200]}...')
print(f'  ArUco: {\"aruco\" in dir(cv2)}')
" 2>&1
echo ""

# 3. ONNX Runtime Check
echo "=== 3. ONNX Runtime Check ==="
python3 ~/q6a_vision_setup/tests/onnxruntime_check.py 2>&1 | grep -E "^\[|Available|Summary|CPU|QNN"
echo ""

# 4. Camera Test
echo "=== 4. Camera Test ==="
timeout 15 python3 ~/q6a_vision_setup/tests/camera_test.py --fourcc MJPG --width 640 --height 480 --fps 30 2>&1 | grep -E "CAMERA|INFO|Results|FPS|Device"
echo ""

# 5. ArUco Generation
echo "=== 5. ArUco Generation Check ==="
python3 ~/q6a_vision_setup/tools/generate_aruco.py --id 0 --size 300 2>&1
echo ""

# 6. ArUco Detection Import
echo "=== 6. ArUco Detection Import ==="
python3 -c "
import cv2
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
print('[OK] ArUco detection available')
" 2>&1
echo ""

# 7. AprilTag Import
echo "=== 7. AprilTag Import ==="
python3 -c "
try:
    import pupil_apriltags
    print(f'[OK] pupil-apriltags: {pupil_apriltags.__version__}')
except:
    try:
        import apriltag
        print('[OK] apriltag available')
    except:
        print('[FAIL] No AprilTag library available')
" 2>&1
echo ""

# 8. GStreamer Version
echo "=== 8. GStreamer Version ==="
gst-launch-1.0 --version 2>&1 | head -2
echo ""

# 9. YOLOv8 Import
echo "=== 9. YOLOv8 Import ==="
python3 -c "
from ultralytics import YOLO
print('[OK] ultralytics available')
" 2>&1
echo ""

echo "=========================================="
echo " Check Complete"
echo "=========================================="

} 2>&1 | tee "$LOG_FILE"

echo ""
echo "[INFO] Log saved to: $LOG_FILE"
