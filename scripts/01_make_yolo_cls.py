#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json, re
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data/name/annotations/Train.json"
IMG_DIR = ROOT / "data/name/images"
BBOX = ROOT / "bbox.txt"
OUT = ROOT / "data/yolo_cls"
TRAIN_LAST = 2630

def read_rois(p):
    r = {}
    for s in p.read_text(encoding="utf-8").splitlines():
        m = re.search(r'label="([^"]+)".*xtl="([^"]+)".*ytl="([^"]+)".*xbr="([^"]+)".*ybr="([^"]+)"', s)
        if m:
            lab = m.group(1)
            x1,y1,x2,y2 = map(lambda v: int(float(v)), m.group(2,3,4,5))
            r[lab] = (x1,y1,x2,y2)
    return r

def open_img(name):
    p = IMG_DIR / name
    if p.exists(): return Image.open(p).convert("RGB")
    p = IMG_DIR / name.lower()
    if p.exists(): return Image.open(p).convert("RGB")
    p = IMG_DIR / name.upper()
    return Image.open(p).convert("RGB")

d = json.loads(ANN.read_text(encoding="utf-8"))
labels = [x["name"] for x in d["categories"]["label"]["labels"]]
rois = read_rois(BBOX)

for it in d["items"]:
    frame = it["attr"]["frame"]
    split = "train" if frame <= TRAIN_LAST else "val"
    img_name = Path(it["image"]["path"]).name

    im = None
    for a in it["annotations"]:
        if a["type"] != "label": 
            continue
        name = labels[a["label_id"]]
        side, cls = name.split("_", 1)
        if side not in ("L", "R"):
            continue
        if im is None:
            im = open_img(img_name)
        x1,y1,x2,y2 = rois[side]
        out_dir = OUT / side / split / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        im.crop((x1,y1,x2,y2)).save(out_dir / img_name)

