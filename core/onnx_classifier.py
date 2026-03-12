import numpy as np
import onnxruntime as ort
from .preprocess import preprocess_for_onnx

def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / (np.sum(e, axis=-1, keepdims=True) + 1e-9)

class ONNXClassifier:
    def __init__(self, model_path):
        providers = ort.get_available_providers()
        use = []
        if "CUDAExecutionProvider" in providers:
            use.append("CUDAExecutionProvider")
        use.append("CPUExecutionProvider")

        self.sess = ort.InferenceSession(str(model_path), providers=use)
        self.inp = self.sess.get_inputs()[0]
        self.out = self.sess.get_outputs()[0]
        self.in_name = self.inp.name
        self.out_name = self.out.name
        self.in_shape = self.inp.shape

    def predict(self, img_bgr):
        x = preprocess_for_onnx(img_bgr, self.in_shape)
        y = self.sess.run([self.out_name], {self.in_name: x})[0]
        y = np.array(y)
        if y.ndim == 2:
            y = y[0]
        probs = y if (y.min() >= 0 and y.max() <= 1 and abs(float(y.sum()) - 1) < 1e-2) else softmax(y)
        cls = int(np.argmax(probs))
        conf = float(probs[cls])
        return cls, conf

