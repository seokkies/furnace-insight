import numpy as np
import pandas as pd
import pytest

from furnace import restore as R
from furnace.data import CHANNELS, load_process, load_samples, process_checks
from furnace.si_models import fit_models

CHOICE = {"method": dict.fromkeys(CHANNELS, "multi"), "tolerance": dict.fromkeys(CHANNELS, 1.0),
          "tolerance_p95": dict.fromkeys(CHANNELS, 0.5), "offered": {c: [1, 6, 24, 168] for c in CHANNELS}}


@pytest.fixture(scope="module")
def process():
    return load_process()


@pytest.fixture(scope="module")
def model(process):
    return R.fit(process)


@pytest.fixture(scope="module")
def part(process):
    s = R.window_starts(R.normal_rows(process), 2015, 480)[0]
    p = process.iloc[s : s + 480]
    assert R.normal_rows(p).all()
    return p


def none_blocked(p):
    return pd.DataFrame(False, p.index, CHANNELS)


def test_abnormal_cells_match_row_rules(process):
    rows = process_checks(process).any(axis=1) | (process[R.TEMPS] > 1500).any(axis=1) | (process["Th"] < 0) | (process[R.TEMPS] < -30).any(axis=1)
    assert (R.abnormal_cells(process).any(axis=1) == rows).all()
    assert (R.normal_rows(process) == ~rows).all()


def test_exactly_1500_is_not_abnormal(part):
    p = part.iloc[:3].copy()
    p.iloc[0, p.columns.get_loc("Tp4")] = 1500.0
    p.iloc[1, p.columns.get_loc("Tp4")] = 1500.1
    assert R.abnormal_cells(p)["Tp4"].tolist() == [False, True, False]
    assert R.normal_rows(p).tolist() == [True, False, True]


def test_negative_hot_blast_temperature_is_abnormal(process, part):
    p = part.iloc[:3].copy()
    p["Th"] = [0.0, -6.93, 1046.0]
    assert R.abnormal_cells(p)["Th"].tolist() == [False, True, False]
    assert R.abnormal_cells(p).to_numpy().sum() == 1
    assert R.normal_rows(p).tolist() == [True, False, True]
    assert R.abnormal_cells(process)["Th"].sum() == 87


def test_temperature_below_floor_is_abnormal(process, part):
    p = part.iloc[:3].copy()
    p["Tp4"] = [-30.0, -30.1, 300.0]
    assert R.abnormal_cells(p)["Tp4"].tolist() == [False, True, False]
    assert (process[R.TEMPS] < -30).to_numpy().sum() == 137


def test_fit_uses_only_given_year(process, model):
    changed = process.copy()
    changed.loc["2014":] = -999.0
    again = R.fit(changed)
    assert again["pair"] == model["pair"] and np.array_equal(again["zz"], model["zz"]) and np.array_equal(again["zy"], model["zy"])


def test_multi_matches_plain_ridge(process, model):
    x = process[R.normal_rows(process) & (process.index.year == 2013)]
    z = ((x[CHANNELS].clip(model["lo"], model["hi"], axis=1) - model["mean"]) / model["std"]).drop(columns="Tp4").to_numpy()
    y = x["Tp4"].to_numpy()
    w = np.linalg.solve(z.T @ z + 10 * np.eye(26), z.T @ (y - y.mean()))
    got = R.estimate(model, x, none_blocked(x))["multi"]["Tp4"]
    assert np.allclose(got, z @ w + y.mean())


@pytest.mark.parametrize("channel", CHANNELS)
def test_own_value_never_enters(model, part, channel):
    changed = part.copy()
    changed[channel] += 37.0
    a, b = (R.estimate(model, p, none_blocked(p)) for p in (part, changed))
    assert a["one"][channel].equals(b["one"][channel])
    assert np.array_equal(a["multi"][channel], b["multi"][channel])


def test_hidden_truth_never_enters(model, part):
    """여러 채널을 함께 가리면 그 값이 무엇이었든 표 전체가 같다."""
    blocked = none_blocked(part)
    blocked.loc[part.index[100:130], ["Tp4", "Tp5", "Tt1"]] = True
    noise = np.random.default_rng(0).normal(400, 900, part.shape)
    changed = part.mask(blocked, pd.DataFrame(noise, part.index, part.columns))
    a, b = (R.restore(model, CHOICE, p, blocked).drop(columns="observed") for p in (part, changed))
    pd.testing.assert_frame_equal(a, b)


def test_future_never_enters(model, part):
    now = 200
    blocked = none_blocked(part)
    blocked.iloc[190:230, CHANNELS.index("Tp4")] = True
    changed, blocked2 = part.copy(), blocked.copy()
    changed.iloc[now + 1 :] = 1.0
    blocked2.iloc[now + 1 :] = False
    a, b = R.restore(model, CHOICE, part, blocked), R.restore(model, CHOICE, changed, blocked2)
    until = a["time"] <= part.index[now]
    pd.testing.assert_frame_equal(a[until], b[until])


def test_input_is_not_modified(model, part):
    before, blocked = part.copy(), R.abnormal_cells(part)
    R.restore(model, CHOICE, part, blocked)
    pd.testing.assert_frame_equal(part, before)


def test_hold_is_last_value_before_gap(part):
    blocked = none_blocked(part)
    blocked.iloc[50:60, 0] = True
    held, gap = R.last_normal(part, blocked), R.gap_hours(blocked)
    assert (held.iloc[50:61, 0] == part.iloc[49, 0]).all()
    assert gap.iloc[48:62, 0].tolist() == [0, 0, *range(1, 11), 0, 0]


def test_pair_and_stop_rules(model, part):
    pair, blocked = model["pair"]["Tp4"], none_blocked(part)
    blocked.iloc[10:12, CHANNELS.index("Tp4")] = True
    blocked.iloc[11, CHANNELS.index(pair)] = True
    stopped = part.copy()
    stopped.iloc[20, CHANNELS.index("Fb")] = 0.0
    t = R.restore(model, CHOICE, stopped, blocked)
    tp4 = t[t["channel"] == "Tp4"].reset_index(drop=True)
    assert tp4.loc[10, "offered"] and np.isfinite(tp4.loc[10, "restored"])
    assert not tp4.loc[11, "restorable"] and np.isnan(tp4.loc[11, "restored"]) and pair in tp4.loc[11, "reason"]
    assert not t.loc[t["time"] == part.index[20], "restorable"].any()


def test_offer_follows_2014_choice_and_length_limit(model, part):
    blocked = none_blocked(part)
    blocked.iloc[10:200, CHANNELS.index("Tp8")] = True
    choice = CHOICE | {"offered": {c: [24] for c in CHANNELS}}
    t = R.restore(model, choice, part, blocked)
    t = t[t["channel"] == "Tp8"]
    assert t.loc[t["offered"], "gap_hours"].tolist() == list(range(7, 25))
    assert t.loc[t["gap_hours"] > 168, "reason"].eq("이상이 168시간을 넘어 검증한 길이 밖").all()


def test_windows_are_normal(process):
    normal = R.normal_rows(process)
    for year, length in ((2015, 24), (2016, 168)):
        s = R.window_starts(normal, year, length)
        cells = s[:, None] + np.arange(-1, length)
        assert normal.to_numpy()[cells].all() and (process.index.year.to_numpy()[cells] == year).all()
    good = (normal & (normal.index.year == 2016)).to_numpy()
    assert len(s) == sum(good[i - 1 : i + 168].all() for i in range(1, len(good) - 167))


def test_si_stacking_matches_full_series(process, model):
    """이어 붙인 168행 계산이 전체 시계열 계산과 같은 추정을 낸다."""
    samples = load_samples()
    models = fit_models(samples, process)
    s, _ = R.si_samples(samples, process)
    s = s.iloc[::60].reset_index(drop=True)
    for name in ("hgb", "ridge27"):
        whole = models[name](process, s["process_cutoff"])
        single = [models[name](process.loc[c - pd.Timedelta("167h") : c], [c])[0] for c in s["process_cutoff"]]
        assert np.allclose(whole, single, atol=1e-9)
