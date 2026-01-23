#!/usr/bin/env python3
# validate_cvat_states.py

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict, Counter

ALLOWED_L = {f"L_{i}" for i in range(4)}
ALLOWED_R = {f"R_{i}" for i in range(4)}
ALLOWED_ALL = ALLOWED_L | ALLOWED_R

def parse_cvat_xml(path: str) -> dict[int, list[str]]:
    """
    Returns: frame -> [label_name, ...]  (only for allowed labels L_*/R_*)
    Supports typical CVAT for video XML exports where frame-level annotations are <tag ... frame="...">.
    Also scans other shape nodes (<box>, <polygon>, <polyline>, <points>, <cuboid>, <skeleton>) just in case.
    """
    tree = ET.parse(path)
    root = tree.getroot()

    frames = defaultdict(list)

    # Common nodes that can carry label and frame
    candidate_nodes = ["tag", "box", "polygon", "polyline", "points", "cuboid", "skeleton"]
    for node_name in candidate_nodes:
        for el in root.iter(node_name):
            label = el.attrib.get("label")
            frame_str = el.attrib.get("frame")
            if label is None or frame_str is None:
                continue
            if label not in ALLOWED_ALL:
                continue
            try:
                frame = int(frame_str)
            except ValueError:
                continue
            frames[frame].append(label)

    return frames

def parse_cvat_json(path: str) -> dict[int, list[str]]:
    """
    Returns: frame -> [label_name, ...]  (only for allowed labels L_*/R_*)
    Tries to support common CVAT JSON dumps that include 'shapes' or 'annotations'.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = defaultdict(list)

    # Heuristics: scan any dicts that look like shapes with (frame, label)
    def walk(obj):
        if isinstance(obj, dict):
            # Common keys
            frame = obj.get("frame")
            label = obj.get("label") or obj.get("label_name") or obj.get("name")
            if isinstance(frame, int) and isinstance(label, str) and label in ALLOWED_ALL:
                frames[frame].append(label)

            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for it in obj:
                walk(it)

    walk(data)
    return frames

def validate(frames_map: dict[int, list[str]], n_frames: int | None):
    if not frames_map:
        print("Не нашёл ни одной метки L_*/R_* в экспорте. Проверь, что лейблы реально называются L_0..L_3 и R_0..R_3.")
        return 2

    max_frame_in_data = max(frames_map.keys())
    inferred_n = max_frame_in_data + 1
    total_frames = n_frames if n_frames is not None else inferred_n

    issues = []
    ok = 0

    # Stats
    per_frame_counts = Counter()
    label_counts = Counter()

    for frame in range(total_frames):
        labels = frames_map.get(frame, [])
        per_frame_counts[len(labels)] += 1
        for lb in labels:
            label_counts[lb] += 1

        # Basic: must have exactly 2 labels
        if len(labels) != 2:
            issues.append((frame, f"Ожидаю 2 метки, а тут {len(labels)}: {labels}"))
            continue

        # Must be one L_* and one R_*
        Ls = [x for x in labels if x.startswith("L_")]
        Rs = [x for x in labels if x.startswith("R_")]

        if len(Ls) != 1 or len(Rs) != 1:
            issues.append((frame, f"Ожидаю 1xL_* и 1xR_*, а тут: {labels}"))
            continue

        # Must be from allowed sets
        if Ls[0] not in ALLOWED_L or Rs[0] not in ALLOWED_R:
            issues.append((frame, f"Недопустимая метка: {labels}"))
            continue

        ok += 1

    # Also check if there are annotations beyond expected frame range
    extra_frames = [f for f in frames_map.keys() if f >= total_frames]
    extra_frames.sort()

    print("=== РЕЗУЛЬТАТ ПРОВЕРКИ ===")
    print(f"Кадров в проверке: {total_frames}")
    print(f"Кадров размечено корректно (ровно 1 L_* + 1 R_*): {ok}/{total_frames}")
    print()
    print("Распределение количества меток на кадр:")
    for k in sorted(per_frame_counts.keys()):
        print(f"  {k} меток: {per_frame_counts[k]} кадров")
    print()
    print("Счётчик меток по классам (сколько раз встречается каждый):")
    for lb in sorted(label_counts.keys()):
        print(f"  {lb}: {label_counts[lb]}")

    if extra_frames:
        print()
        print(f"⚠️ Найдены метки за пределами [0..{total_frames-1}]. Примеры: {extra_frames[:10]}{' ...' if len(extra_frames) > 10 else ''}")

    if issues:
        print()
        print(f"❌ Ошибки/аномалии: {len(issues)}")
        print("Первые 30 проблемных кадров:")
        for fr, msg in issues[:30]:
            print(f"  frame={fr}: {msg}")
        return 1

    print()
    print("✅ Всё ок: на каждом кадре ровно две метки (одна L_* и одна R_*) из допустимого набора.")
    return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="name/annotations/Train.json")
    ap.add_argument("--n_frames", type=int, default=3694, help="Сколько кадров должно быть (по умолчанию 3694)")
    args, unknown = ap.parse_known_args()

    path = args.path
    ext = os.path.splitext(path.lower())[1]

    if ext == ".xml":
        frames_map = parse_cvat_xml(path)
    elif ext == ".json":
        frames_map = parse_cvat_json(path)
    else:
        print("Поддерживаются только .xml или .json экспорты CVAT.")
        return 2

    return validate(frames_map, args.n_frames)

if __name__ == "__main__":
    sys.exit(main())
