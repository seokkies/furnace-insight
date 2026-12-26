import numpy as np
import pandas as pd
import pytest

from furnace import sensor_verdict as sv
from furnace.data import CHANNELS
from furnace.events import group_events

T = pd.date_range("2015-01-01", periods=12, freq="h")
RULES = {"min_together": 3, "stop_pressure": 0.3, "compared": [c for c in CHANNELS if c not in ("Th", "Tc", "H2", "R", "dP")]}


def base():
    r = pd.DataFrame([(t, c) for t in T for c in CHANNELS], columns=["time", "channel"])
    return r.assign(observed=100.0, restored=100.0, tolerance=5.0, offered=False, reason="정상 기록")


def put(r, hour, channel, **values):
    for k, v in values.items():
        r.loc[(r["time"] == T[hour]) & (r["channel"] == channel), k] = v


def flags(*marks):
    f = pd.DataFrame([(T[h], c, k) for h, c, k in marks], columns=["time", "channel", "flag"])
    return f.astype({"time": "datetime64[ns]"})


def run(r, f):
    return sv.judge(r, f, group_events(f), RULES)[0].set_index(["time", "channel"])


def test_each_rule():
    r = base()
    put(r, 1, "Tp4", observed=2000.0, reason="짝 채널 Tp3도 이상")
    put(r, 2, "Tp4", observed=2000.0, offered=True)
    put(r, 3, "Fb", observed=0.0)
    put(r, 3, "Ph", observed=0.01)
    put(r, 4, "Fb", observed=0.0)  # 압력이 그대로라 정지가 아니다
    put(r, 5, "Tt1", observed=120.0)
    put(r, 8, "Tt1", observed=120.0)
    f = flags(
        (1, "Tp4", "over_1500"), (2, "Tp4", "over_1500"), (3, "Fb", "physical"), (3, "Ph", "local"), (4, "Fb", "physical"),
        (5, "Tt1", "jump"), (5, "Tt2", "jump"), (5, "Tt3", "jump"), (6, "Tt1", "jump"), (6, "Tt2", "jump"),
        (7, "Tt1", "stuck"), (7, "Tt2", "stuck"), (7, "Tt3", "stuck"),
    )
    v = run(r, f)["verdict"]
    assert v[T[1], "Tp4"] == sv.HOLD
    assert v[T[2], "Tp4"] == sv.CHECK
    assert (v[T[3]] == sv.CAUTION).all()
    assert v[T[4], "Fb"] == sv.HOLD and v[T[4], "Tt1"] == sv.USE
    assert v[T[5], "Tt1"] == sv.CHECK  # 함께 벗어났어도 복원 추정과 차이가 크다
    assert v[T[5], "Tt2"] == sv.CAUTION
    assert v[T[6], "Tt1"] == sv.CHECK  # 두 채널은 기준 미만
    assert (v[T[7]][["Tt1", "Tt2", "Tt3"]] == sv.CHECK).all()  # 멈춘 값은 함께 변함이 아니다
    assert v[T[8], "Tt1"] == sv.USE and v[T[0], "Fb"] == sv.USE


def test_tolerance_edge():
    """함께 벗어난 세 채널 중 복원 추정과의 차이가 허용 폭을 넘은 칸만 대조 필요다. 폭과 같으면 넘은 것이 아니다."""
    r = base()
    put(r, 5, "Tt1", observed=105.0)
    put(r, 5, "Tt2", observed=105.001)
    v = run(r, flags((5, "Tt1", "jump"), (5, "Tt2", "jump"), (5, "Tt3", "jump")))["verdict"][T[5]]
    assert (v["Tt1"], v["Tt2"], v["Tt3"]) == (sv.CAUTION, sv.CHECK, sv.CAUTION)


def test_all_wall_channels_over_1500_are_held():
    r, hot = base(), [(1, c, "over_1500") for c in sv.TOP + sv.WALL]
    for h, c, _ in hot:
        put(r, h, c, observed=2000.0, reason="짝 채널도 이상")
    assert (run(r, flags(*hot))["verdict"][T[1]][sv.TOP + sv.WALL] == sv.HOLD).all()


def test_overlapping_flags_make_one_row():
    r = base()
    put(r, 1, "Tp4", observed=2000.0, reason="짝 채널 Tp3도 이상")
    out = run(r, flags((1, "Tp4", "jump"), (1, "Tp4", "over_1500"), (1, "Tp4", "local")))
    row = out.loc[(T[1], "Tp4")]
    assert row["verdict"] == sv.HOLD and row["flags"] == "over_1500,local,jump" and row["event_id"].startswith("over_1500")
    assert len(out) == len(T) * len(CHANNELS) and out.index.is_unique
    assert out["reason"].str.len().gt(0).all() and out["reason"].str.endswith(".").all()


def test_row_order_does_not_matter():
    r, f = base(), flags((1, "Tt1", "jump"), (2, "Tt1", "jump"), (2, "Tt2", "local"), (2, "Tp1", "jump"), (5, "Ph", "stuck"))
    a = sv.judge(r, f, group_events(f), RULES)[0]
    mixed = f.sample(frac=1, random_state=42)
    b = sv.judge(r.sample(frac=1, random_state=42), mixed, group_events(mixed), RULES)[0]
    pd.testing.assert_frame_equal(a, b)


def test_time_gap_is_filled_and_held():
    out = run(base()[lambda d: d["time"] != T[4]], flags((3, "Tt1", "jump"), (5, "Tt1", "jump")))
    assert len(out) == len(T) * len(CHANNELS)
    assert (out.loc[T[4], "verdict"] == sv.HOLD).all() and out.loc[T[4], "reason"].str.contains("값이 없음").all()


def test_future_does_not_change_the_past():
    r, f = base(), flags((2, "Tt1", "jump"), (3, "Tt1", "jump"))
    later = base()
    later.loc[later["time"] > T[3], ["observed", "restored"]] = [3000.0, 1.0]
    g = flags((2, "Tt1", "jump"), (3, "Tt1", "jump"), *[(h, c, "over_1500") for h in range(4, 12) for c in ("Tt1", "Tp1", "Tp2")])
    cols = ["verdict", "reason", "flags"]
    pd.testing.assert_frame_equal(run(r, f).loc[T[0]:T[3], cols], run(later, g).loc[T[0]:T[3], cols])


def test_pressure_difference_is_not_counted_twice():
    at = {c: i for i, c in enumerate(CHANNELS)}
    m = np.zeros((2, len(CHANNELS)), bool)
    m[0, [at["Ph"], at["dP"]]] = True
    m[1, at["dP"]] = True
    assert sv.moved_count(m).tolist() == [1, 1]


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        run(pd.concat([base(), base().head(1)]), flags((1, "Tt1", "jump")))
    with pytest.raises(ValueError):
        sv.grid(base(), flags((1, "Tt1", "unknown")))


def test_calibration_ignores_later_years():
    rng, t = np.random.default_rng(42), pd.date_range("2013-12-25", "2015-01-10", freq="h")
    r = pd.DataFrame([(a, c) for a in t for c in CHANNELS], columns=["time", "channel"])
    r = r.assign(observed=100.0 + rng.normal(size=len(r)), restored=100.0, tolerance=1.0, offered=False, reason="정상 기록")
    f = pd.DataFrame([(a, c, "jump") for a in list(t[5:9]) + list(t[1000:1004]) for c in CHANNELS[:8]], columns=["time", "channel", "flag"])
    hours = {c: [1] for c in CHANNELS}
    changed = r.copy()
    changed.loc[changed["time"].dt.year == 2015, "observed"] = 9999.0
    assert sv.calibrate(r, f, hours)[:2] == sv.calibrate(changed, f, hours)[:2]
