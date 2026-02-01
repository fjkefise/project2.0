from dataclasses import dataclass
from typing import Optional

from core.config import (
    MIN_VISIBLE_WINDOW_S,
    MIN_X2_RUN_S,
    X2_EARLY_MAX_S,
    REMOVAL_END_HIDE_MAX_S,
)

@dataclass
class SideFSM:
    side: str

    in_window: bool = False
    start_t: float = 0.0

    first2_t: Optional[float] = None
    current2_run_start: Optional[float] = None
    max2_run: float = 0.0

    last_non3_state: int = 0
    last_state: int = 0
    x1_after2_count: int = 0
    fired_in_window: bool = False

    def reset_window(self):
        self.in_window = False
        self.start_t = 0.0
        self.first2_t = None
        self.current2_run_start = None
        self.max2_run = 0.0
        self.x1_after2_count = 0
        self.fired_in_window = False
        self.last_state = 0

    def update(self, state: int, t: float, x1_confirm_frames: int = 10) -> Optional[dict]:
        if state == 3:
            state = self.last_non3_state
        else:
            self.last_non3_state = state

        if not self.in_window:
            if state in (1, 2):
                self.in_window = True
                self.start_t = t
                self.first2_t = t if state == 2 else None
                self.current2_run_start = t if state == 2 else None
                self.max2_run = 0.0
                self.x1_after2_count = 0
                self.fired_in_window = False
            self.last_state = state
            return None

        event = None

        if state == 2:
            if self.current2_run_start is None:
                self.current2_run_start = t
            if self.first2_t is None:
                self.first2_t = t
            self.x1_after2_count = 0

        elif state == 1:
            if self.current2_run_start is not None:
                self.max2_run = max(self.max2_run, t - self.current2_run_start)
                self.current2_run_start = None

            if self.last_state == 2:
                self.x1_after2_count = 1
            elif self.x1_after2_count > 0:
                self.x1_after2_count += 1

            if not self.fired_in_window and self.x1_after2_count >= x1_confirm_frames and self.first2_t is not None:
                if (
                    (self.first2_t - self.start_t) <= X2_EARLY_MAX_S
                    and self.max2_run >= MIN_X2_RUN_S
                    and (t - self.start_t) >= MIN_VISIBLE_WINDOW_S
                ):
                    self.fired_in_window = True
                    event = {"side": self.side, "type": "removal_X2_to_X1_confirmed", "t": t}

        else:
            if self.current2_run_start is not None:
                self.max2_run = max(self.max2_run, t - self.current2_run_start)
                self.current2_run_start = None

            if not self.fired_in_window and self.first2_t is not None:
                if (
                    (t - self.start_t) >= MIN_VISIBLE_WINDOW_S
                    and (self.first2_t - self.start_t) <= X2_EARLY_MAX_S
                    and self.max2_run >= MIN_X2_RUN_S
                    and (t - self.first2_t) <= REMOVAL_END_HIDE_MAX_S
                ):
                    event = {"side": self.side, "type": "removal_X2_to_hide", "t": t}

            self.reset_window()

        self.last_state = state
        return event
