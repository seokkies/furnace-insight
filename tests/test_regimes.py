import numpy as np
import pandas as pd
import pytest

from furnace import regimes as G
from furnace.data import load_process


@pytest.fixture(scope="module")
def process():
    return load_process()


@pytest.fixture(scope="module")
def x(process):
    return G.features(process)


def test_si_and_temperatures_are_not_inputs(process, x):
    assert len(x.columns) == 26 and not [c for c in x if c.lower().startswith(("si", "tt", "tp"))]
    changed = process.copy()
    changed[[c for c in process if c.startswith("T") and c[1] in "tp"]] = 0.0
    pd.testing.assert_frame_equal(G.features(changed), x)


def test_rows_touching_bad_records_are_empty(process, x):
    bad = (process["Fb"] <= 0) | (process["CO2"] < 0) | (process["H2"] < 0)
    assert x[bad].isna().all(axis=None) and x[bad.shift(1, fill_value=True)].isna().all(axis=None)
    assert x[~bad & ~bad.shift(1, fill_value=True)].notna().all(axis=None)


def test_later_years_do_not_change_the_model(process, x):
    changed = process.copy()
    changed.loc["2015":] *= 1.3
    a = G.fit(x.dropna().loc[:"2014"], 3)
    b = G.fit(G.features(changed).dropna().loc[:"2014"], 3)
    assert np.array_equal(a["centers"], b["centers"])


def test_numbers_follow_training_size_and_repeat(x):
    train = x.dropna().loc[:"2014"]
    a, b = G.fit(train, 4), G.fit(train, 4)
    n = np.bincount(G.assign(a, train)[0], minlength=4)
    assert (np.diff(n) <= 0).all() and np.array_equal(a["centers"], b["centers"])


def test_transitions_do_not_cross_gaps():
    t = pd.date_range("2015-01-01", periods=8, freq="h")
    state = pd.Series([0, 0, 1, np.nan, 2, 2, np.nan, 0], t)
    n = G.transitions(state)
    assert n[["from_state", "to_state", "hours"]].to_numpy().tolist() == [[0, 0, 1], [0, 1, 1], [2, 2, 1]]
    missing_hour = G.transitions(pd.Series([0.0, 1.0], t[[0, 2]]))
    assert missing_hour.empty


def test_stays():
    state = pd.Series([0, 0, 1, 1, 1, 0, np.nan, 0, 0], pd.date_range("2015-01-01", periods=9, freq="h"), dtype=float)
    s = G.stays(state)
    assert s["hours"].tolist() == [2, 3, 1, 2] and s["cut"].tolist() == [True, False, True, True]


def test_choose_k():
    ari = {k: {"train_median": v} for k, v in zip(range(2, 6), (0.95, 0.85, 0.7, 0.6))}
    assert G.choose_k(ari) == 3
    assert G.choose_k({k: {"train_median": v["train_median"] - 0.3} for k, v in ari.items()}) == 2
