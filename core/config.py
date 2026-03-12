from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

def pick(*paths: Path) -> Path:
    for p in paths:
        if p.exists():
            return p
    return paths[-1]

STATE_MODEL = pick(
    MODELS_DIR / "state_yolo11s_cls_quantized.onnx",
    MODELS_DIR / "state_yolo11s_cls_simplified.onnx",
    MODELS_DIR / "state_yolo11s_cls.onnx",
)

COUNT_MODEL = pick(
    MODELS_DIR / "count_yolo11n_cls_quantized.onnx",
    MODELS_DIR / "count_yolo11n_cls_simplified.onnx",
    MODELS_DIR / "count_yolo11n_cls.onnx",
)

BBOX_TXT = ROOT / "bbox.txt"
BBOX_LINE_L = 7
BBOX_LINE_R = 8

# smoothing / confirms
STATE_WIN = 8
COUNT_WIN = 4
COUNT_CONFIRM = 5
COUNT_CONF_THR = 0.55

# session + flush
ENTER_FR = 2
EXIT_FR = 2
X1_HOLD = 2

# output
EVENTS_CSV_PATH = ROOT / "events.csv"

# mjpeg pacing
MJPEG_SLEEP_S = 0.03

