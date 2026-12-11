"""Escalating audio alerts played on a background thread (never blocks video).

Level 1 WARNING  - one soft chime when the warning starts
Level 2 DROWSY   - medium beep repeated about every 0.7 s
Level 3 WAKE UP  - loud, high-pitched beeps with almost no pause
"""
from __future__ import annotations

import sys
import threading
import time


def _beep(freq: int, ms: int) -> None:
    if sys.platform.startswith("win"):
        import winsound

        winsound.Beep(freq, ms)
    else:  # macOS / Linux: terminal bell as a simple fallback
        sys.stdout.write("\a")
        sys.stdout.flush()
        time.sleep(ms / 1000)


class AlertPlayer:
    PATTERNS = {2: (1000, 300, 0.4), 3: (1700, 400, 0.08)}   # freq Hz, duration ms, pause s

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.level = 0
        self._last_level = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        if enabled:
            self._thread.start()

    def set_level(self, level: int) -> None:
        self.level = level

    def _run(self) -> None:
        while not self._stop.is_set():
            lvl = self.level
            try:
                if lvl == 1 and self._last_level == 0:
                    _beep(600, 150)
                elif lvl in self.PATTERNS:
                    freq, ms, pause = self.PATTERNS[lvl]
                    _beep(freq, ms)
                    time.sleep(pause)
                    self._last_level = lvl
                    continue
            except Exception:  # audio device missing -> stay silent, keep running
                pass
            self._last_level = lvl
            time.sleep(0.05)

    def close(self) -> None:
        self._stop.set()
