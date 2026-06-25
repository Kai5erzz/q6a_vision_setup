# Project Structure

This project follows the Q6A layout:

```text
vision_framework/
  camera/       V4L2/OpenCV camera open and auto-detect helpers
  comm/         Binary frame protocol and optional serial transport
  detection/    DetectorBase plus Jetson TensorRT YOLO implementation
  runtime/      VisionLoop and config helpers
  utils/        FPS and drawing helpers
  web/          Flask MJPEG preview

apps/
  yolo_trt/     Runnable Jetson YOLO TensorRT app

tools/
  convert_yolo.py   ONNX/PT to TensorRT engine conversion interface
  trt_inspect.py    Print TensorRT engine IO tensors

scripts/
  list_cameras.sh
  convert_onnx_to_engine.sh
  benchmark_yolo_trt.sh
```

The framework contract is the same as Q6A: implement a detector with
`detect(frame) -> DetectionResult`, then plug it into `VisionLoop`.
