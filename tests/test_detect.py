import numpy as np
import pandas as pd
import pytest

from furnace import data, detect

W = 24


def toy(hours=24 * 730, seed=0):
    """27열 잡음 계열(2013~2014)."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2013-01-01", periods=hours, freq="h", name="time")
    return pd.DataFrame(500 + 10 * rng.standard_normal((hours, 27)), index=index, columns=data.CHANNELS)


@pytest.fixture(scope="module")
def process():
    return toy()


@pytest.fixture(scope="module")
def rules(process):
    return detect.fit_rules(process, W)


def flags_at(flags, time, channel):
    return set(flags.loc[(flags["time"] == time) & (flags["channel"] == channel), "flag"])


def test_past_median_excludes_the_present():
    x = np.arange(10.0)[None]
    med, mad = detect.past_median_mad(x, 4)
    assert np.isnan(med[0, :4]).all()
    assert med[0, 4] == 1.5 and mad[0, 4] == 1.0


def test_past_median_with_gaps():
    x = np.array([[1.0, np.nan, 3, 5, 9, np.nan, np.nan, np.nan, 0]])
    med, mad = detect.past_median_mad(x, 4)
    assert med[0, 4] == 3 and mad[0, 4] == 2  # 1, 3, 5
    assert np.isnan(med[0, 8]) and np.isnan(mad[0, 8])  # 네 칸 중 셋이 비었다


def test_choose_window_rule(monkeypatch):
    """2014년까지만 쓰고, 결측과 원본 표시가 있던 창을 뺀 종류별 탐지율의 평균으로 고른다."""
    kinds = ["튐", "고정", "고정", "고정", "결측", "튐"]
    detected = {24: [0, 0, 1, 1, 1, 1], 72: [1, 0, 0, 1, 0, 0], 168: [0, 1, 1, 1, 0, 0]}  # 평균 0.33, 0.67, 0.5
    seen = []

    def inject(process, rules, window, period, seed, mask):
        seen.append((process.index.max(), *period))
        table = pd.DataFrame({"kind": kinds, "detected": np.array(detected[window], bool), "seed": seed, "start": range(6)})
        return table.assign(strength=1.0, duration_h=1, channel="Fb", sign=1, original_flagged=[False] * 5 + [window == 168])

    monkeypatch.setattr(detect, "fit_rules", lambda process, window: seen.append((process.index.max(),)))
    monkeypatch.setattr(detect, "flag_table", lambda process, rules, window: pd.DataFrame(columns=["time", "channel", "flag"]))
    monkeypatch.setattr(detect, "inject", inject)
    best, rates = detect.choose_window(toy(24 * 1000))
    assert best == 72
    assert [round(rates[w]["mean"], 2) for w in ("24", "72", "168")] == [0.33, 0.67, 0.5]
    last = pd.Timestamp("2014-12-31 23:00")
    assert {s[0] for s in seen} == {last} and {s[1:] for s in seen if len(s) > 1} == {(pd.Timestamp("2014-01-01"), last)}


def test_run_length():
    assert detect.run_length(np.array([[1.0, 1, 1, 2, np.nan, np.nan, 2]])).tolist() == [[1, 2, 3, 1, 0, 0, 1]]


def test_each_reason_is_marked(process, rules):
    p = process.copy()
    t = p.index[12000:]
    p.loc[t[0], "Tt1"] = np.nan
    p.loc[t[0], "Fb"] = 0
    p.loc[t[0], "CO2"] = -1
    p.loc[t[0], "Tp4"] = 3311.2
    p.loc[t[0], "Tp9"] = -30.0
    p.loc[t[0], "Tp10"] = -30.1
    p.loc[t[0] : t[9], "Tp5"] = p.loc[t[0], "Tp5"]
    f = detect.flag_table(p, rules, W)
    assert flags_at(f, t[0], "Tt1") == {"missing"}
    assert "physical" in flags_at(f, t[0], "Fb") and "physical" in flags_at(f, t[0], "CO2")
    assert {"over_1500", "jump", "out_of_range", "local"} <= flags_at(f, t[0], "Tp4")
    assert "physical" not in flags_at(f, t[0], "Tp9") and "physical" in flags_at(f, t[0], "Tp10")
    h = rules.loc["Tp5", "stuck_hours"]
    assert "stuck" not in flags_at(f, t[h - 2], "Tp5") and "stuck" in flags_at(f, t[h - 1], "Tp5")


def test_values_are_kept(process, rules):
    p = process.copy()
    p.iloc[12000, 0] = 0
    before = p.copy()
    f = detect.flag_table(p, rules, W)
    pd.testing.assert_frame_equal(p, before)
    row = f[(f["time"] == p.index[12000]) & (f["flag"] == "physical")].iloc[0]
    assert row["value"] == 0


def test_duplicate_and_absent_hours(process, rules):
    p = pd.concat([process.iloc[:12000], process.iloc[[11999]], process.iloc[12001:]])
    f = detect.flag_table(p, rules, W)
    twice = f[f["flag"] == "duplicate_time"]
    assert set(twice["time"]) == {process.index[11999]} and len(twice) == 27
    gone = f[f["flag"] == "missing"]
    assert set(gone["time"]) == {process.index[12000]} and len(gone) == 27


def test_future_values_do_not_change_past_flags(process, rules):
    cut = 12000
    p = process.copy()
    p.iloc[cut:] = 9999
    key = ["time", "channel", "flag"]
    full = detect.flag_table(process, rules, W)
    changed = detect.flag_table(p, rules, W)
    stop = process.index[cut]
    pd.testing.assert_frame_equal(
        full.loc[full["time"] < stop, key].reset_index(drop=True),
        changed.loc[changed["time"] < stop, key].reset_index(drop=True),
    )


def test_rules_ignore_years_after_2014(process, rules):
    later = toy(24 * 30, seed=9).set_axis(pd.date_range("2015-01-01", periods=720, freq="h"), axis=0) * 50
    pd.testing.assert_frame_equal(detect.fit_rules(pd.concat([process, later]), W), rules)


def test_budget_holds_in_2014(process, rules):
    f = detect.flag_table(process, rules, W)
    q = process.loc["2014"]
    f = f[f["time"].dt.year == 2014]
    for _, g in f[f["flag"].isin(["stuck", "jump", "out_of_range", "local"])].groupby(["flag", "channel"]):
        assert len(g) <= detect.BUDGET * len(q)


def test_flag_rate_counts_a_cell_once():
    p = toy(48)
    f = pd.DataFrame({"time": [p.index[0]] * 2 + [p.index[1]], "channel": ["Fb"] * 3, "flag": ["a", "b", "a"]})
    assert detect.flag_rate(f, p) == 2 / (48 * 27)
    assert detect.flag_rate(f, p, by_channel=True)["Fb"] == 2 / 48


@pytest.mark.parametrize("kind", detect.KINDS)
def test_corrupt_changes_only_the_window(kind):
    x = np.random.default_rng(1).normal(size=(3, 40))
    keep = x.copy()
    out = detect.corrupt(x, kind, [2.0, -2.0, 2.0], 30, np.random.default_rng(0))
    np.testing.assert_array_equal(x, keep)
    np.testing.assert_array_equal(out[:, :30], x[:, :30])
    assert (np.isnan(out[:, 30:]) | (out[:, 30:] != x[:, 30:])).all()
    if kind == "점진 이동":
        assert out[0, -1] - x[0, -1] == pytest.approx(2.0)
    if kind == "고정":
        assert (out[:, 30:] == x[:, [29]]).all()


def test_injection_matches_flagging_the_whole_series(process, rules):
    """창만 잘라 계산한 탐지가 전체 계열에 같은 오류를 넣고 표시한 결과와 같다."""
    period = pd.Timestamp("2014-02-01"), process.index[-1]
    empty = np.zeros((27, len(process)), bool)
    t = detect.inject(process, rules, W, period, 42, empty)
    pick = t[t["kind"].isin(["편향", "고정"]) & t["channel"].isin(["Fb", "Tp4"])].groupby(["kind", "channel"]).head(3)
    assert len(pick) == 12
    for r in pick.itertuples():
        p = process.copy()
        rows, c = p.index.get_loc(r.start) + np.arange(r.duration_h), p.columns.get_loc(r.channel)
        if r.kind == "편향":
            p.iloc[rows, c] += r.sign * r.strength * rules.loc[r.channel, "spread"]
        else:
            p.iloc[rows, c] = p.iloc[rows[0] - 1, c]
        f = detect.flag_table(p, rules, W)
        f = f[(f["channel"] == r.channel) & f["time"].isin(p.index[rows])]
        assert r.detected == (len(f) > 0)
        if r.detected:
            assert r.delay_h == (f["time"].min() - r.start) / data.HOUR


def test_already_flagged_windows_are_left_out_of_the_rate():
    t = pd.DataFrame(
        {"kind": "편향", "original_flagged": [True, False, False, False], "detected": [True, True, False, True],
         "delay_h": [0, 4, np.nan, 2]}
    )
    r = detect.injection_rates(t, ["kind"])[0]
    assert (r["windows"], r["original_flagged"], r["clean"], r["detected"]) == (4, 1, 3, 2)
    assert r["rate"] == pytest.approx(2 / 3) and r["delay_median_h"] == 3


# ---- 실제 자료

@pytest.fixture(scope="module")
def real():
    p = data.load_process()
    rules = detect.fit_rules(p, W)
    return p, rules, detect.flag_table(p, rules, W)


def test_fixed_rule_counts(real):
    p, _, f = real
    physical = f[f["flag"] == "physical"].groupby("channel").size()
    assert physical["Fb"] == 280 and physical["CO2"] == 372 and physical["H2"] == 279
    assert physical.reindex(detect.data.TOP + detect.data.WALL).sum() == 137
    hot = f[(f["flag"] == "over_1500") & (f["time"].dt.year == 2016)].groupby("channel").size()
    assert hot["Tp4"] == 532 and hot["Tp3"] == 29 and hot["Tp5"] == 26


def test_budget_holds_in_the_record(real):
    p, _, f = real
    f = f[(f["time"].dt.year == 2014) & f["flag"].isin(["stuck", "jump", "out_of_range", "local"])]
    assert f.groupby(["flag", "channel"]).size().max() <= detect.BUDGET * len(p.loc["2014"])


def test_2014_flag_rate_is_within_the_limit(real):
    p, _, f = real
    assert detect.flag_rate(f, p.loc["2014"]) <= detect.LIMIT


def test_rules_do_not_move_when_evaluation_years_are_removed(real):
    p, rules, _ = real
    pd.testing.assert_frame_equal(detect.fit_rules(p.loc[:"2014"], W), rules)
