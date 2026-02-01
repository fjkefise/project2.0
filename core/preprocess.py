import numpy as np
import cv2
from PIL import Image

def resize_shortest_edge(img, short_edge):
    w, h = img.size
    if w < h:
        return img.resize((short_edge, int(h * short_edge / w)))
    return img.resize((int(w * short_edge / h), short_edge))

def center_crop(img, size):
    w, h = img.size
    left = (w - size) // 2
    top = (h - size) // 2
    return img.crop((left, top, left + size, top + size))

def preprocess_ultralytics_default(roi_bgr, imgsz):
    rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    img = resize_shortest_edge(img, imgsz)
    img = center_crop(img, imgsz)

    x = img.resize((imgsz, imgsz))
    x = np.asarray(x).astype("float32") / 255.0
    x = x.transpose(2, 0, 1)[None, ...]
    return x

