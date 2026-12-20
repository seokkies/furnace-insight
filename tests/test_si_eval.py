import os

import numpy as np
import pandas as pd
import pytest

from furnace import data, metrics, si_eval
from furnace.data import CHANNELS, TOP, WALL

needs_data = pytest.mark.skipif(not os.environ.get("FURNACE_DATA"), reason="FURNACE_DATA 가 없다")


@pytest.fixture(scope="module")
def real():
    process, samples = data.load_process(), data.load_samples()
    pred, models = si_eval.predict_all(samples, process)
    return process, samples, pred, models, si_eval.rule_inputs(pred, samples, process)


def toy_process(hours=400):
    rng = np.random.default_rng(0)
    values = 100 + rng.normal(size=(hours, len(CHANNELS)))
    return pd.DataFrame(values, index=pd.date_range("2015-01-01", periods=hours, freq="h"), columns=CHANNELS)


def test_inject_changes_only_the_tail_of_one_channel():
    p = toy_process()
    stacked, ends = si_eval.stack_windows(p, p.index[[200, 399]])
    before = stacked.copy()
    assert list(stacked.loc[ends[1]]) == list(p.iloc[399])
    for kind, strength, hours in [("편향", 3, 24), ("급등", 10, 1), ("고정", 0, 6), ("결측", 0, 4), ("온도 극단값", 2000, 24)]:
        changed = si_eval.inject(stacked, "Tp4", kind, strength, hours, unit=2.0)
        pd.testing.assert_frame_equal(changed.drop(columns="Tp4"), stacked.drop(columns="Tp4"))
        moved = (changed["Tp4"] != stacked["Tp4"]).to_numpy().reshape(-1, si_eval.WINDOW)
        assert moved.sum(axis=1).tolist() == [hours, hours]
        assert moved[:, -hours:].all()
    assert changed["Tp4"].iloc[-1] == 2000
    stuck = si_eval.inject(stacked, "Fb", "고정", 0, 6, unit=1.0)["Fb"].to_numpy()
    assert (stuck[-6:] == stacked["Fb"].iloc[-7]).all()
    pd.testing.assert_frame_equal(stacked, before)


def test_stack_windows_refuses_short_history():
    p = toy_process()
    with pytest.raises(ValueError):
        si_eval.stack_windows(p, p.index[[100]])


def test_thresholds_keep_the_2014_hold_rate_under_the_cap():
    r = pd.DataFrame({"model_gap": np.arange(100) / 1000, "n_out_of_range": [0] * 80 + [1] * 12 + [2] * 5 + [3] * 3})
    for cap, k in ((0.05, 3), (0.10, 2), (0.20, 1)):
        t = si_eval.thresholds(r, cap)
        assert t["n_out_of_range"] == k
        assert (r["model_gap"] > t["model_gap"]).mean() <= cap


def test_compare_with_random_separates_useful_and_useless_rules():
    rng = np.random.default_rng(1)
    month = np.repeat([f"m{i:02d}" for i in range(20)], 100)
    e = rng.exponential(0.08, 2000)
    good = e > np.quantile(e, 0.9)
    useless = np.tile(np.arange(100) < 10, 20)
    for hold, expected in ((good, "이점 있음"), (useless, "이점 없음"), (np.zeros(2000, bool), "걸린 시료 없음")):
        r = si_eval.compare_with_random(e, e > metrics.BIG_ERROR, hold, month)
        assert si_eval.verdict(r, [r, r]) == expected
        if hold.any():
            assert r["random_mae_lo"] < r["mae_all"] < r["random_mae_hi"]
            assert r["big_caught"] + r["big_rest"] == r["big_all"]
            assert (r["big_excess"] > 50) == (expected == "이점 있음")


def test_one_event_rule_is_not_called_consistent():
    month = np.repeat([f"m{i:02d}" for i in range(17)], 100)
    e = np.full(1700, 0.08)
    e[100:200] = 0.5
    hold = e > 0.2
    r = si_eval.compare_with_random(e, hold, hold, month)
    assert r["held_months"] == 1
    assert si_eval.verdict(r, [r, r]) == "무작위보다 낮지만 일관되지 않음"


def test_backward_path_drops_the_worst_channel_first():
    cost = {"a": 0.0, "b": 3.0, "c": 1.0}
    path = si_eval.backward_path("abc", lambda sets: [sum(cost[c] for c in s) for s in sets])
    assert path == [("a", "b", "c"), ("a", "c"), ("a",)]


def test_groups_cover_every_channel_once():
    assert sorted(c for g in si_eval.GROUPS.values() for c in g) == sorted(CHANNELS)


@needs_data
def test_predictions_match_baseline_scores(real):
    _, _, pred, _, _ = real
    late = pred["sample_time"].dt.year >= 2015
    s = metrics.score(pred.loc[late, "si"], pred.loc[late, "hgb"])
    assert s["n"] == 6221
    assert s["mae"] == pytest.approx(0.0839, abs=2e-4)
    assert 315 <= s["big_error"] <= 345
    assert metrics.score(pred.loc[late, "si"], pred.loc[late, "ridge27"])["negative"] == 139


@needs_data
def test_rule_inputs_do_not_depend_on_measured_si(real):
    process, samples, pred, _, rules = real
    assert not {"si", "prior_si_ok"} & set(rules.columns)
    assert rules["sample_id"].is_unique and len(rules) == 4880 + 6221
    changed = pred.assign(si=9.0)
    pd.testing.assert_frame_equal(si_eval.rule_inputs(changed, samples.assign(si=9.0), process), rules)


@needs_data
def test_thresholds_use_only_2014(real):
    _, _, _, _, rules = real
    first = rules["sample_time"].dt.year == 2014
    for cap in si_eval.HOLD_CAPS:
        t = si_eval.thresholds(rules[first], cap)
        assert (rules.loc[first, "model_gap"] > t["model_gap"]).mean() <= cap
        assert (rules.loc[first, "n_out_of_range"] >= t["n_out_of_range"]).mean() <= cap


@needs_data
def test_hot_channel_matches_the_tp4_event(real):
    process, _, _, _, rules = real
    r = rules.set_index("sample_id").loc["S201603010010"]
    assert r["hot_channels"] == "Tp4" and r["n_hot"] == 1
    one = process.loc[: r["process_cutoff"], TOP + WALL].iloc[-4:]
    assert (one.max() > 1500).sum() == 1


@needs_data
def test_interval_is_the_2014_residual_quantile(real):
    _, _, pred, _, _ = real
    t = si_eval.interval_table(pred)
    first = pred[pred["sample_time"].dt.year == 2014]
    for level in (80, 90):
        row = t[(t["model"] == "hgb") & (t["level"] == level)].iloc[0]
        inside = (first["si"] - first["hgb"]).between(row["add_lo"], row["add_hi"])
        assert inside.mean() == pytest.approx(level / 100, abs=0.01)


@needs_data
def test_stacked_windows_reproduce_the_estimates(real):
    process, _, pred, models, _ = real
    some = si_eval.sensitivity_sample(pred, process).iloc[::25]
    assert not si_eval.flagged_within(process, some["process_cutoff"], 168).any()
    stacked, ends = si_eval.stack_windows(process, some["process_cutoff"])
    for m in ("hgb", "ridge27"):
        np.testing.assert_allclose(models[m](stacked, ends), some[m], atol=1e-6)


@needs_data
def test_removed_channel_does_not_reach_the_model(real):
    process, samples, _, _, _ = real
    year = samples["sample_time"].dt.year.to_numpy()
    keep = [c for c in CHANNELS if c not in ("Fb", "Tp4")]
    broken = process.assign(Fb=-5.0, Tp4=9999.0)
    for m in ("hgb", "ridge27"):
        a, b = (si_eval.fit_predict(m, p, samples, keep, year == 2013, year == 2014) for p in (process, broken))
        np.testing.assert_array_equal(a, b)


@needs_data
def test_full_channel_set_is_the_fixed_model(real):
    process, samples, pred, _, _ = real
    year = samples["sample_time"].dt.year.to_numpy()
    for m in ("hgb", "ridge27"):
        again = si_eval.fit_predict(m, process, samples, CHANNELS, year <= 2014, year >= 2015)
        np.testing.assert_allclose(again, pred.loc[pred["sample_time"].dt.year >= 2015, m], atol=1e-12)


@needs_data
def test_high_si_cases_follow_the_rule(real):
    process, samples, pred, _, rules = real
    cases, counts = si_eval.high_si_cases(pred, rules, process, samples)
    assert counts["고Si"] == 129
    assert len(cases) <= 5 and cases["event"].is_unique
    assert (cases["si"] >= 0.8).all() and (cases["abs_error"] > 0.2).all()
    assert not si_eval.flagged_within(process, cases["process_cutoff"], 168).any()
