"""Unit tests for the drowsiness state machine (no camera / TF needed)."""
import pytest

from drowsiness.config import load_config
from drowsiness.inference.monitor import DrowsinessMonitor

FPS = 30
OPEN = dict(p_closed=0.05, ear=0.30, mar=0.05)
CLOSED = dict(p_closed=0.95, ear=0.08, mar=0.05)
YAWN = dict(p_closed=0.10, ear=0.26, mar=0.80)


@pytest.fixture
def cfg():
    c = load_config()
    c["app"]["calibration_seconds"] = 2
    return c


def feed(mon, start, seconds, frame):
    state, t = None, start
    for i in range(int(seconds * FPS)):
        t = start + i / FPS
        state = mon.update(t, **frame)
    return state, t + 1 / FPS


def calibrated(cfg):
    mon = DrowsinessMonitor(cfg)
    state, t = feed(mon, 0.0, 2.2, OPEN)
    assert mon.calibrated
    return mon, t


def test_calibration_sets_personal_baseline(cfg):
    mon, _ = calibrated(cfg)
    assert mon.ear_open == pytest.approx(0.30)
    assert 0.45 <= mon.threshold <= 0.85


def test_calibration_raises_threshold_for_high_baseline(cfg):
    """e.g. glasses make the CNN slightly unsure even with open eyes."""
    mon = DrowsinessMonitor(cfg)
    feed(mon, 0.0, 2.2, dict(p_closed=0.55, ear=0.30, mar=0.05))
    assert mon.threshold > 0.5


def test_open_eyes_stay_awake(cfg):
    mon, t = calibrated(cfg)
    state, _ = feed(mon, t, 5, OPEN)
    assert state.level == 0 and not state.eyes_closed


def test_blink_is_not_an_alarm(cfg):
    mon, t = calibrated(cfg)
    state, t = feed(mon, t, 0.2, CLOSED)
    assert state.eyes_closed and state.level == 0
    state, t = feed(mon, t, 1, OPEN)
    assert state.level == 0 and state.blinks == 1


def test_long_closure_alarms_then_escalates(cfg):
    mon, t = calibrated(cfg)
    alarm = cfg["app"]["closed_seconds_alarm"]
    state, t = feed(mon, t, alarm + 0.2, CLOSED)
    assert state.level == 2
    state, t = feed(mon, t, cfg["app"]["escalate_after_seconds"] + 0.2, CLOSED)
    assert state.level == 3
    state, _ = feed(mon, t, 0.5, OPEN)
    assert state.level < 2


def test_perclos_warning(cfg):
    cfg["app"]["perclos_window_seconds"] = 10
    mon, t = calibrated(cfg)
    for _ in range(12):  # 0.3 s closed every 1 s -> ~30 % PERCLOS, no long closure
        state, t = feed(mon, t, 0.3, CLOSED)
        state, t = feed(mon, t, 0.7, OPEN)
    assert state.perclos > cfg["app"]["perclos_warning"]
    assert state.level == 1


def test_yawns_trigger_warning(cfg):
    mon, t = calibrated(cfg)
    for _ in range(cfg["app"]["yawn_warning_count"]):
        state, t = feed(mon, t, 1.5, YAWN)
        state, t = feed(mon, t, 2.0, OPEN)
    assert state.yawns_recent == cfg["app"]["yawn_warning_count"]
    assert state.level == 1


def test_no_face(cfg):
    mon, t = calibrated(cfg)
    state = mon.update(t, None, None, None)
    assert not state.face and "no face" in state.reasons and state.level == 0


def test_yawn_survives_jitter_and_moderate_mar(cfg):
    mon, t = calibrated(cfg)
    # moderate yawn (MAR 0.45) with brief dips below threshold
    for i in range(40):
        mar = 0.45 if i % 8 else 0.2
        state = mon.update(t, 0.1, 0.26, mar)
        t += 0.05
    assert state.yawns_recent == 1
