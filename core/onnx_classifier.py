import numpy as np
import onnxruntime as ort
from core.config import IMGSZ, PROVIDERS
from core.preprocess import preprocess_ultralytics_default

class OnnxClassifier:
    def __init__(self, onnx_path):
        self.sess = ort.InferenceSession(str(onnx_path), providers=PROVIDERS)
        self.inp = self.sess.get_inputs()[0].name

    def predict_class(self, roi_bgr) -> int:
        x = preprocess_ultralytics_default(roi_bgr, IMGSZ)
        out = self.sess.run(None, {self.inp: x})[0]
        return int(np.argmax(out))
