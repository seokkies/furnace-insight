import numpy as np
import pandas as pd
import pytest

from furnace import lags as L
from furnace.data import CHANNELS, load_process, load_samples
from furnace.restore import normal_rows


@pytest.fixture(scope="module")
def process():
    return load_process()


def test_lagged_row_is_old_enough(process):
    t = load_samples()["sample_time"]
    clock = process.assign(**{c: process.index.astype("int64") for c in CHANNELS})
    unit = pd.Timedelta("1h") // pd.Timedelta(1, process.index.unit)
    for lag in L.LAGS:
        used = L.lagged(clock, t, lag)[:, 0]
        age = (t.astype(process.index.dtype).astype("int64").to_numpy() - used) / unit
        assert np.nanmin(age) >= lag and np.nanmax(age) < lag + 1 and np.isnan(age).sum() <= 12


def test_every_lag_uses_the_same_normal_sample(process):
    s = load_samples()
    t = s["sample_time"][L.common(process, s["sample_time"])]
    ok = normal_rows(process)
    for lag in L.LAGS:
        assert ok.reindex((t - pd.Timedelta(hours=lag)).dt.floor("h")).eq(True).all()


def test_spearman_matches_pandas_and_bootstrap_is_fixed():
    rng = np.random.default_rng(0)
    t = pd.date_range("2013-01-01", periods=600, freq="h")
    x = rng.normal(size=(600, 3)).round(1)
    y = (x[:, [0]] + rng.normal(size=(600, 1))).round(1)
    rho, lo, hi, blocks = L.spearman_blocks(x, y, t, n_boot=200)
    expected = [pd.Series(x[:, i]).corr(pd.Series(y[:, 0]), method="spearman") for i in range(3)]
    assert np.allclose(rho[:, 0], expected) and blocks == 4
    assert (lo <= rho).all() and (rho <= hi).all()
    again = L.spearman_blocks(x, y, t, n_boot=200)
    assert np.array_equal(lo, again[1]) and np.array_equal(hi, again[2])


def test_interval_close_to_reranked_bootstrap(process):
    """순위를 다시 매기지 않는 근사가 매번 새로 매긴 구간과 크게 다르지 않다."""
    s = load_samples()
    s = s[L.common(process, s["sample_time"]) & (s["sample_time"].dt.year == 2016)]
    x, y = L.lagged(process, s["sample_time"], 3)[:, [0]], s[["si"]].to_numpy()
    _, lo, hi, _ = L.spearman_blocks(x, y, s["sample_time"])
    week = ((s["sample_time"] - pd.Timestamp("2013-01-01")).dt.days // 7).to_numpy()
    rows = [np.flatnonzero(week == w) for w in np.unique(week)]
    rng, boot = np.random.default_rng(1), []
    for _ in range(1000):
        i = np.concatenate([rows[b] for b in rng.integers(len(rows), size=len(rows))])
        boot.append(pd.Series(x[i, 0]).corr(pd.Series(y[i, 0]), method="spearman"))
    assert np.allclose(np.quantile(boot, [0.025, 0.975]), [lo[0, 0], hi[0, 0]], atol=0.05)
