import os
import time, threading, csv, json, re, math
from pathlib import Path
import cv2

from . import config
from .onnx_classifier import ONNXClassifier
from .fsm import MultiFSM

NUM_LINE = re.compile(r"^\s*[+-]?\d")

def _read_bbox_txt_default(path: Path, line_l: int, line_r: int):
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s and NUM_LINE.match(s):
            lines.append(s)

    def parse(n):
        xtl, ytl, xbr, ybr = map(float, lines[n - 1].split()[:4])
        return (math.floor(xtl), math.floor(ytl), math.ceil(xbr), math.ceil(ybr))

    return [parse(line_l), parse(line_r)]

def _clamp(box, w, h):
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(1, min(int(x2), w))
    y2 = max(1, min(int(y2), h))
    return (x1, y1, x2, y2)

class VideoProcessor:
    def __init__(self):
        self.mock = os.getenv("MOCK_MODE", "0") == "1"

        if not self.mock:
            self.state = ONNXClassifier(config.STATE_MODEL)
            self.count = ONNXClassifier(config.COUNT_MODEL)
        else:
            self.state = None
            self.count = None

        self.lock = threading.Lock()
        self.running = False
        self.video_path = ""
        self.frame_idx = 0
        self.fps = 0.0
        self.last_update_ts = 0.0
        self.last_jpeg = None

        self.machine_count = 2
        self.bboxes = _read_bbox_txt_default(config.BBOX_TXT, config.BBOX_LINE_L, config.BBOX_LINE_R)
        self.fsm = MultiFSM(self.machine_count)

        self._stop = False
        self._thread = None

        self._csv_f = None
        self._csv_w = None

    def configure(self, machine_count=None, bboxes=None):
        with self.lock:
            if machine_count:
                self.machine_count = int(machine_count)
            if bboxes:
                self.bboxes = [(int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])) for b in bboxes]
                self.machine_count = len(self.bboxes)
            self.fsm = MultiFSM(self.machine_count)

    def start(self, video_path: str, machine_count=None, bboxes=None):
        self.stop()
        if machine_count or bboxes:
            self.configure(machine_count=machine_count, bboxes=bboxes)

        with self.lock:
            self.video_path = video_path
            self.running = True
            self.frame_idx = 0
            self.fps = 0.0
            self.last_update_ts = 0.0
            self.last_jpeg = None
            self._stop = False
            self.fsm = MultiFSM(self.machine_count)

            if self._csv_f:
                try: self._csv_f.close()
                except Exception: pass

            self._csv_f = open(config.EVENTS_CSV_PATH, "w", newline="", encoding="utf-8")
            self._csv_w = csv.DictWriter(self._csv_f, fieldnames=[
                "event_time_s","frame_idx","side","machine_id","event_type","delta",
                "L_count","R_count","total","counts_json"
            ])
            self._csv_w.writeheader()
            self._csv_f.flush()

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        with self.lock:
            self._stop = True
            self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self.lock:
            if self._csv_f:
                try:
                    self._csv_f.flush()
                    self._csv_f.close()
                except Exception:
                    pass
            self._csv_f = None
            self._csv_w = None

    def status(self):
        with self.lock:
            machines = []
            for t in self.fsm.tr:
                machines.append({
                    "id": t.mid,
                    "state": t.smooth_state,
                    "count": t.removed,
                    "in_session": t.in_session,
                    "last_confirmed_count": t.last_count,
                    "last_delta": t.last_delta,
                })

            # совместимость на время, пока фронт не переделан
            Lc = machines[0]["count"] if len(machines) >= 1 else 0
            Rc = machines[1]["count"] if len(machines) >= 2 else 0
            Ls = machines[0]["state"] if len(machines) >= 1 else None
            Rs = machines[1]["state"] if len(machines) >= 2 else None

            return {
                "running": bool(self.running),
                "video_path": self.video_path,
                "fps": float(self.fps),
                "frame_idx": int(self.frame_idx),
                "total": int(self.fsm.total),

                "machine_count": int(self.machine_count),
                "machines": machines,

                "L_count": int(Lc),
                "R_count": int(Rc),
                "L_state": Ls,
                "R_state": Rs,

                "last_update_ts": float(self.last_update_ts),
            }

    def get_jpeg(self):
        with self.lock:
            return self.last_jpeg

    def _loop(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            with self.lock:
                self.running = False
            return

        t0 = time.time()
        last_t = t0
        nfps = 0

        try:
            while True:
                with self.lock:
                    if self._stop:
                        self.running = False
                        break

                ok, frame = cap.read()
                if not ok:
                    with self.lock:
                        self.running = False
                    break

                self.frame_idx += 1
                nfps += 1

                now = time.time()
                dt = now - last_t
                if dt >= 0.5:
                    self.fps = nfps / dt
                    nfps = 0
                    last_t = now

                t_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if t_s <= 0:
                    t_s = now - t0

                h, w = frame.shape[:2]

                with self.lock:
                    bboxes = list(self.bboxes)
                    n = self.machine_count

                rois = []
                boxes = []
                for i in range(n):
                    x1, y1, x2, y2 = _clamp(bboxes[i], w, h)
                    boxes.append((x1, y1, x2, y2))
                    rois.append(frame[y1:y2, x1:x2].copy())

                if self.mock:
                    # mock: всегда X2, а count убывает 4->3->2->1->0 каждые ~120 кадров
                    raw_states = [2] * n
                    need_count, ev1 = self.fsm.update_states(raw_states, self.frame_idx, t_s)

                    count_preds = [None] * n
                    count_confs = [None] * n
                    for i in range(n):
                        if need_count[i]:
                            step = (self.frame_idx // 120) % 5   # 0..4
                            count_preds[i] = 4 - step            # 4,3,2,1,0
                            count_confs[i] = 0.99
                else:
                    raw_states = []
                    for roi in rois:
                        s, _ = self.state.predict(roi)
                        raw_states.append(s)

                    need_count, ev1 = self.fsm.update_states(raw_states, self.frame_idx, t_s)

                    count_preds = [None] * n
                    count_confs = [None] * n
                    for i in range(n):
                        if need_count[i]:
                            c, conf = self.count.predict(rois[i])
                            count_preds[i] = c
                            count_confs[i] = conf

                ev2 = self.fsm.update_counts(count_preds, count_confs, self.frame_idx, t_s)


                if self._csv_w:
                    for ev in ev1 + ev2:
                        self._csv_w.writerow(ev)
                    self._csv_f.flush()

                # overlay
                out = frame.copy()
                for i, t in enumerate(self.fsm.tr):
                    x1, y1, x2, y2 = boxes[i]
                    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 170, 255), 2)
                    ss = "-" if t.smooth_state is None else str(t.smooth_state)
                    txt = f"M{i+1} X{ss}  rm={t.removed}  c={t.last_count if t.last_count is not None else '-'}"
                    cv2.putText(out, txt, (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

                    if self.frame_idx - t.last_delta_frame < 30:
                        cv2.putText(out, f"+{t.last_delta}", (x1, min(h - 10, y2 + 25)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 3)

                cv2.putText(out, f"TOTAL: {self.fsm.total}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

                ok2, jpg = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok2:
                    with self.lock:
                        self.last_jpeg = jpg.tobytes()
                        self.last_update_ts = time.time()

        finally:
            cap.release()
            with self.lock:
                self.running = False

