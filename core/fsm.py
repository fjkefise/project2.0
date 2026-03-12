from dataclasses import dataclass, field
from collections import deque
import statistics
import json

from . import config

def mode_last_tie(vals):
    if not vals:
        return None
    freq = {}
    for v in vals:
        freq[v] = freq.get(v, 0) + 1
    mx = max(freq.values())
    best = [k for k, c in freq.items() if c == mx]
    if len(best) == 1:
        return best[0]
    return vals[-1]

def med(vals):
    return int(statistics.median(vals)) if vals else None

@dataclass
class Tracker:
    mid: int
    last_non3: int = 0
    state_win: deque = field(default_factory=lambda: deque(maxlen=8))
    smooth_state: int | None = None

    in_session: bool = False
    present: int = 0
    absent: int = 0
    x1_streak: int = 0

    count_win: deque = field(default_factory=lambda: deque(maxlen=config.COUNT_WIN))
    cand: int | None = None
    cand_streak: int = 0
    last_count: int | None = None

    # session min/max accounting (compact)
    sess_max: int | None = None
    sess_min: int | None = None
    removed_sess: int = 0
    x1_max_copy: int | None = None  # snapshot of sess_max after X1 holds N frames
    x1_copied: bool = False
    finalized: bool = False
    removed: int = 0
    last_delta: int = 0
    last_delta_frame: int = -10_000

    def reset_session(self):
        self.in_session = False
        self.present = self.absent = 0
        self.x1_streak = 0
        self.count_win.clear()
        self.cand = None
        self.cand_streak = 0
        self.last_count = None
        self.sess_max = None
        self.sess_min = None
        self.removed_sess = 0
        self.x1_max_copy = None
        self.x1_copied = False
        self.finalized = False
class MultiFSM:
    def __init__(self, n: int):
        self.n = n
        self.tr = [Tracker(i + 1) for i in range(n)]

    @property
    def total(self):
        return sum(t.removed for t in self.tr)

    def counts_list(self):
        return [t.removed for t in self.tr]

    def update_states(self, raw_states, frame_idx: int, t_s: float):
        need_count = [False] * self.n
        events = []

        for i, t in enumerate(self.tr):
            rs = int(raw_states[i])

            s = t.last_non3 if rs == 3 else rs
            if rs != 3:
                t.last_non3 = rs

            t.state_win.append(s)
            t.smooth_state = mode_last_tie(list(t.state_win))

            ss = t.smooth_state

            if ss in (1, 2):
                t.present += 1
                t.absent = 0
            else:
                t.absent += 1
                t.present = 0

            if (not t.in_session) and t.present >= config.ENTER_FR:
                t.in_session = True
                t.x1_streak = 0
                t.count_win.clear()
                t.cand = None
                t.cand_streak = 0
                t.last_count = None
                t.sess_max = None
                t.sess_min = None
                t.removed_sess = 0
                t.x1_max_copy = None
                t.x1_copied = False
                t.finalized = False
            if t.in_session and t.absent >= config.EXIT_FR:
                t.reset_session()
                continue

            if not t.in_session:
                continue

            if ss == 1:
                t.x1_streak += 1
            else:
                t.x1_streak = 0
            # After X1 holds 5 frames: snapshot sess_max (copy is important) and align removed to this copy.
            # This prevents late/noisy max updates during X1 from changing the final expected.
            if ss == 1 and (not t.x1_copied) and t.x1_streak == 1 and t.sess_max is not None:
                t.x1_max_copy = int(t.sess_max)  # snapshot
                t.x1_copied = True

                expected = int(t.x1_max_copy)
                if expected < 0:
                    expected = 0
                delta = expected - int(t.removed_sess)
                if delta != 0:
                    events.append(self._event(t, delta, frame_idx, t_s))
                t.removed_sess = expected
                t.sess_min = 0
                t.last_count = 0
                t.finalized = True

            need_count[i] = (ss in (1, 2))
        return need_count, events

    def update_counts(self, count_preds, count_confs, frame_idx: int, t_s: float):
        events = []
        for i, t in enumerate(self.tr):
            if not t.in_session:
                continue
            if t.smooth_state not in (1, 2):
                continue

            cp = count_preds[i]
            cc = count_confs[i]
            if cp is None or cc is None or cc < config.COUNT_CONF_THR:
                continue

            t.count_win.append(int(cp))
            c = med(list(t.count_win))
            if c is None:
                continue

            if t.cand == c:
                t.cand_streak += 1
            else:
                t.cand = c
                t.cand_streak = 1

            if t.cand_streak < config.COUNT_CONFIRM:
                continue

            stable = c

            s = int(stable)
            t.last_count = s

            # update session max (always)
            if t.sess_max is None or s > t.sess_max:
                t.sess_max = s

            # update session min; on each NEW confirmed minimum, recompute removed and emit only increment
            if t.sess_min is None:
                t.sess_min = s
            elif s < t.sess_min:
                t.sess_min = s
                if t.sess_max is not None:
                    new_removed = int(t.sess_max) - int(t.sess_min)
                    if new_removed < 0:
                        new_removed = 0
                    delta = new_removed - int(t.removed_sess)
                    if (not t.finalized) and delta > 0:
                        events.append(self._event(t, delta, frame_idx, t_s))
                    t.removed_sess = new_removed
                continue
                events.append(self._event(t, delta, frame_idx, t_s))
            else:
                t.last_count = stable

        return events

    def _event(self, t: Tracker, delta: int, frame_idx: int, t_s: float):
        t.removed += int(delta)
        t.last_delta = int(delta)
        t.last_delta_frame = frame_idx

        # CSV совместимость: side L/R только для первых 2 машин
        side = ""
        if t.mid == 1:
            side = "L"
        elif t.mid == 2:
            side = "R"

        return {
            "event_time_s": f"{t_s:.3f}",
            "frame_idx": str(frame_idx),
            "side": side,
            "machine_id": str(t.mid),
            "event_type": "remove",
            "delta": str(int(delta)),
            "L_count": str(self.tr[0].removed) if self.n >= 1 else "0",
            "R_count": str(self.tr[1].removed) if self.n >= 2 else "0",
            "total": str(self.total),
            "counts_json": json.dumps(self.counts_list(), ensure_ascii=False),
        }

