import time
import csv
import threading
from collections import deque, Counter
from dataclasses import dataclass
from typing import Optional

import cv2

from core.config import (
    MODEL_L,
    MODEL_R,
    ROI_L,
    ROI_R,
    EVENTS_CSV,
    SMOOTH_N,
    X1_CONFIRM_FRAMES,
    FLASH_S,
    REALTIME_PLAYBACK,
)

from core.onnx_classifier import OnnxClassifier
from core.fsm import SideFSM


def mode_int(values):
    return Counter(values).most_common(1)[0][0]


def clamp_roi(roi, w, h):
    x1, y1, x2, y2 = roi
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(1, min(int(x2), w))
    y2 = max(1, min(int(y2), h))
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        raise ValueError(f"Invalid ROI {roi} for frame {w}x{h}")
    return x1, y1, x2, y2


@dataclass
class ProcessorState:
    running: bool = False
    video_path: Optional[str] = None
    fps: float = 30.0
    frame_idx: int = 0

    L_count: int = 0
    R_count: int = 0

    L_flash_until: float = 0.0
    R_flash_until: float = 0.0

    L_state: int = 0
    R_state: int = 0

    last_jpeg: Optional[bytes] = None
    last_update_ts: float = 0.0

    csv_file: Optional[object] = None
    csv_writer: Optional[csv.DictWriter] = None


class VideoProcessor:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = ProcessorState()
        self.thread: Optional[threading.Thread] = None

        self.clf_L = OnnxClassifier(MODEL_L)
        self.clf_R = OnnxClassifier(MODEL_R)

        self.buf_L = deque(maxlen=SMOOTH_N)
        self.buf_R = deque(maxlen=SMOOTH_N)

        self.fsm_L = SideFSM("L")
        self.fsm_R = SideFSM("R")

    # ================= CSV =================

    def _open_csv(self):
        f = open(EVENTS_CSV, "w", newline="", encoding="utf-8")
        w = csv.DictWriter(
            f,
            fieldnames=[
                "event_time_s",
                "frame_idx",
                "side",
                "event_type",
                "delta",
                "L_count",
                "R_count",
                "total",
            ],
        )
        w.writeheader()
        f.flush()
        self.state.csv_file = f
        self.state.csv_writer = w

    def _log_event(self, t_s, frame_idx, side, event_type, delta):
        total = self.state.L_count + self.state.R_count
        row = {
            "event_time_s": round(t_s, 3),
            "frame_idx": frame_idx,
            "side": side,
            "event_type": event_type,
            "delta": delta,
            "L_count": self.state.L_count,
            "R_count": self.state.R_count,
            "total": total,
        }
        if self.state.csv_writer:
            self.state.csv_writer.writerow(row)
            self.state.csv_file.flush()

    # ================= lifecycle =================

    def stop(self):
        with self.lock:
            self.state.running = False

        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)

        with self.lock:
            if self.state.csv_file:
                try:
                    self.state.csv_file.close()
                except Exception:
                    pass
            self.state.csv_file = None
            self.state.csv_writer = None

    def start_video(self, video_path: str):
        self.stop()

        with self.lock:
            self.state = ProcessorState(
                running=True,
                video_path=video_path,
            )
            self._open_csv()
            self.buf_L.clear()
            self.buf_R.clear()
            self.fsm_L = SideFSM("L")
            self.fsm_R = SideFSM("R")

        self.thread = threading.Thread(
            target=self._run_video_loop,
            daemon=True,
        )
        self.thread.start()

    # ================= main loop =================

    def _run_video_loop(self):
        with self.lock:
            video_path = self.state.video_path

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1e-3:
            fps = 30.0

        with self.lock:
            self.state.fps = float(fps)

        frame_dt = 1.0 / fps
        last_frame_time = time.perf_counter()

        while True:
            with self.lock:
                if not self.state.running:
                    break
                frame_idx = self.state.frame_idx

            ok, frame = cap.read()
            if not ok:
                break

            t_s = frame_idx / fps
            h, w = frame.shape[:2]

            lx1, ly1, lx2, ly2 = clamp_roi(ROI_L, w, h)
            rx1, ry1, rx2, ry2 = clamp_roi(ROI_R, w, h)

            roiL = frame[ly1:ly2, lx1:lx2].copy()
            roiR = frame[ry1:ry2, rx1:rx2].copy()

            raw_L = self.clf_L.predict_class(roiL)
            raw_R = self.clf_R.predict_class(roiR)

            if raw_L == 3:
                raw_L = self.fsm_L.last_non3_state
            if raw_R == 3:
                raw_R = self.fsm_R.last_non3_state

            self.buf_L.append(raw_L)
            self.buf_R.append(raw_R)

            smooth_L = mode_int(self.buf_L)
            smooth_R = mode_int(self.buf_R)

            event_L = self.fsm_L.update(
                smooth_L, t_s, x1_confirm_frames=X1_CONFIRM_FRAMES
            )
            event_R = self.fsm_R.update(
                smooth_R, t_s, x1_confirm_frames=X1_CONFIRM_FRAMES
            )

            now = time.perf_counter()

            with self.lock:
                self.state.L_state = smooth_L
                self.state.R_state = smooth_R

            if event_L:
                with self.lock:
                    self.state.L_count += 4
                    self.state.L_flash_until = now + FLASH_S
                self._log_event(t_s, frame_idx, "L", event_L["type"], 4)

            if event_R:
                with self.lock:
                    self.state.R_count += 4
                    self.state.R_flash_until = now + FLASH_S
                self._log_event(t_s, frame_idx, "R", event_R["type"], 4)

            annotated = frame.copy()

            cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), (0, 0, 255), 2)
            cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (255, 0, 0), 2)

            cv2.putText(
                annotated,
                f"L X{smooth_L}",
                (lx1, max(20, ly1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )
            cv2.putText(
                annotated,
                f"R X{smooth_R}",
                (rx1, max(20, ry1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2,
            )

            with self.lock:
                Lc = self.state.L_count
                Rc = self.state.R_count
                Lflash = self.state.L_flash_until
                Rflash = self.state.R_flash_until

            cv2.putText(
                annotated,
                f"L: {Lc}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3,
            )
            cv2.putText(
                annotated,
                f"R: {Rc}",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 0, 0),
                3,
            )
            cv2.putText(
                annotated,
                f"TOTAL: {Lc + Rc}",
                (30, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                3,
            )

            if now < Lflash:
                cv2.putText(
                    annotated,
                    "+4",
                    (lx1 + 10, ly1 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.6,
                    (0, 0, 255),
                    4,
                )

            if now < Rflash:
                cv2.putText(
                    annotated,
                    "+4",
                    (rx1 + 10, ry1 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.6,
                    (255, 0, 0),
                    4,
                )

            ok_jpg, jpg = cv2.imencode(
                ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            )
            if ok_jpg:
                with self.lock:
                    self.state.last_jpeg = jpg.tobytes()
                    self.state.last_update_ts = time.time()
                    self.state.frame_idx += 1

            if REALTIME_PLAYBACK:
                elapsed = time.perf_counter() - last_frame_time
                to_sleep = frame_dt - elapsed
                if to_sleep > 0:
                    time.sleep(to_sleep)
                last_frame_time = time.perf_counter()

        cap.release()
        with self.lock:
            self.state.running = False

