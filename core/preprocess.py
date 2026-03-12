import numpy as np
import cv2

def preprocess_for_onnx(img_bgr, input_shape):
    shp = list(input_shape)

    def as_int(x, fb):
        try:
            return int(x)
        except Exception:
            return fb

    if len(shp) != 4:
        raise ValueError(f"bad input shape: {input_shape}")

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # NCHW: (1,3,H,W)
    if shp[1] == 3:
        h = as_int(shp[2], 224)
        w = as_int(shp[3], 224)
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        return x

    # NHWC: (1,H,W,3)
    if shp[-1] == 3:
        h = as_int(shp[1], 224)
        w = as_int(shp[2], 224)
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        x = (rgb.astype(np.float32) / 255.0)[None, ...]
        return x

    # fallback
    h = as_int(shp[2], 224)
    w = as_int(shp[3], 224)
    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    return x

