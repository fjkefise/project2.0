from pathlib import Path
import onnxruntime as ort

PROJECT_ROOT = Path(".")

MODEL_L = PROJECT_ROOT / "models/L/L_yolo11n_cls_quantized.onnx"
MODEL_R = PROJECT_ROOT / "models/R/R_yolo11n_cls_quantized.onnx"

UPLOAD_DIR = PROJECT_ROOT / "_uploads"
OUTPUT_DIR = PROJECT_ROOT / "_outputs"
EVENTS_CSV = OUTPUT_DIR / "events.csv"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

IMGSZ = 320
SMOOTH_N = 10
X1_CONFIRM_FRAMES = 10
FLASH_S = 1.0
REALTIME_PLAYBACK = True

ROI_L = (20, 337, 425, 662)
ROI_R = (704, 412, 1090, 720)

MIN_VISIBLE_WINDOW_S = 0.8
MIN_X2_RUN_S = 0.3
X2_EARLY_MAX_S = 1.0
REMOVAL_END_HIDE_MAX_S = 1.0
_AVAILABLE_PROVIDERS = ort.get_available_providers()

if "CUDAExecutionProvider" in _AVAILABLE_PROVIDERS:
    PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
else:
    PROVIDERS = ["CPUExecutionProvider"]
