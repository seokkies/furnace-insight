import numpy as np
import pandas as pd
import pytest

from furnace import data, events

T0 = pd.Timestamp("2016-01-01")


def marks(*rows, flag="over_1500"):
    """(채널, 시작 시각, 시간 수) 묶음을 표시 표로 만든다."""
    parts = [
        pd.DataFrame({"time": pd.date_range(T0 + a * data.HOUR, periods=n, freq="h"), "channel": c, "flag": flag})
        for c, a, n in rows
    ]
    return pd.concat(parts, ignore_index=True)


def grouped(flags, flag="over_1500"):
    e = events.group_events(flags)
    return e[e["flag"] == flag].reset_index(drop=True)


def test_gap_splits_runs():
    r = events.runs(marks(("Tp4", 0, 3), ("Tp4", 4, 2)))
    assert [(a, b) for a, b in zip(r["start"], r["end"])] == [
        (T0, T0 + 2 * data.HOUR), (T0 + 4 * data.HOUR, T0 + 5 * data.HOUR)
    ]


def test_channels_that_move_together_are_one_event():
    e = grouped(marks(("Tt1", 0, 27), ("Tp1", 0, 28), ("Tp4", 0, 26)))
    assert len(e) == 1
    assert e.loc[0, ["kind", "hours", "n_channels", "full_hours"]].tolist() == ["동시", 28, 3, 26]


def test_short_overlap_does_not_join_a_long_single_channel_event():
    e = grouped(marks(("Tp4", 0, 500), ("Tp3", 100, 3)))
    assert e["kind"].tolist() == ["단독", "단독"]
    long = e[e["channels"] == "Tp4"].iloc[0]
    assert (long["hours"], long["single_hours"], long["multi_hours"]) == (500, 497, 3)


def test_order_of_rows_does_not_change_events():
    f = marks(("Tt1", 0, 27), ("Tp1", 1, 28), ("Tp4", 40, 9), ("Tp3", 47, 3))
    pd.testing.assert_frame_equal(events.group_events(f), events.group_events(f.sample(frac=1, random_state=1)))


def test_reasons_are_grouped_separately_and_together():
    f = pd.concat([marks(("Tp4", 0, 5)), marks(("Tp4", 5, 5), flag="jump")])
    e = events.group_events(f).set_index("flag")
    assert e.loc["over_1500", "hours"] == 5 and e.loc["jump", "hours"] == 5 and e.loc["any", "hours"] == 10


def test_spearman_matches_pandas():
    x = pd.DataFrame(np.random.default_rng(0).integers(0, 9, (60, 4)).astype(float))
    np.testing.assert_allclose(events.spearman(x), x.corr("spearman"))


# ---- 실제 자료

@pytest.fixture(scope="module")
def hot_events():
    p = data.load_process()
    hit = (p[data.TOP + data.WALL] > 1500).stack()
    f = hit[hit].rename_axis(["time", "channel"]).reset_index()[["time", "channel"]].assign(flag="over_1500")
    return grouped(f)


def test_long_events_in_the_record(hot_events):
    e = hot_events[hot_events["hours"] >= 24].reset_index(drop=True)
    assert e["start"].astype(str).tolist() == [
        "2015-11-14 02:00:00", "2015-12-20 07:00:00", "2016-01-28 14:00:00", "2016-02-25 15:00:00"
    ]
    assert e["channels"].tolist()[:2] == ["Tp8", "Tp8"] and e["hours"].tolist()[:2] == [35, 28]
    together, alone = e.iloc[2], e.iloc[3]
    assert together["kind"] == "동시" and together["n_channels"] == 14 and together["full_hours"] == 26
    assert str(together["full_start"]) == "2016-01-28 14:00:00" and str(together["full_end"]) == "2016-01-29 15:00:00"
    assert alone["kind"] == "단독" and alone["channels"] == "Tp4"
    assert (alone["hours"], alone["single_hours"], alone["multi_hours"]) == (506, 503, 3)
    assert str(alone["end"]) == "2016-03-17 16:00:00"
    assert together["event_id"] != alone["event_id"]
