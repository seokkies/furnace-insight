import numpy as np
import pandas as pd
import pytest

from furnace import data, metrics
from furnace.baseline import build_predictions
from furnace.si_models import fit_models, hgb_inputs, ridge_inputs


@pytest.fixture(scope="session")
def process():
    return data.load_process()


@pytest.fixture(scope="session")
def samples():
    return data.load_samples()


@pytest.fixture(scope="session")
def table():
    return data.load("model_table")


@pytest.fixture(scope="session")
def predictions(samples, process):
    return build_predictions(samples, process)


def test_source_hashes():
    assert data.source_hashes() == data.SHA256


def test_missing_data_path_is_an_error(monkeypatch):
    monkeypatch.delenv("FURNACE_DATA", raising=False)
    with pytest.raises(RuntimeError):
        data.data_dir()


def test_cache_is_rebuilt_when_source_changes(monkeypatch, tmp_path):
    frames = {k: pd.DataFrame({"a": [1]}) for k in ("process", "si", "model_table")}
    reads = []
    monkeypatch.setattr(data, "OUTPUTS", tmp_path)
    monkeypatch.setattr(data, "_read_sources", lambda: reads.append(1) or frames)
    monkeypatch.setattr(data, "source_hashes", lambda: {"f": "1"})
    data.load("si")
    data.load("si")
    assert len(reads) == 1
    monkeypatch.setattr(data, "source_hashes", lambda: {"f": "2"})
    data.load("si")
    assert len(reads) == 2


def test_row_counts(process, samples):
    n = data.exclusion_counts(data.label_si(data.load("si"), process))
    assert process.shape == (29602, 27) and len(data.SENSORS) == 26
    assert (n["Si 기록"], n["Si 0 이하"], n["양수 Si"]) == (16589, 16, 16573)
    assert (n["양수 중 공정 조건 미충족"], n["분석 대상"]) == (66, 16507)
    assert samples["sample_time"].dt.year.value_counts().to_dict() == {2013: 5406, 2014: 4880, 2015: 4784, 2016: 1437}
    prior = samples[samples["prior_si_ok"]]
    assert (len(prior), (prior["split"] != "test").sum()) == (16352, 10197)


def test_process_checks(process):
    checks = data.process_checks(process)
    assert checks.sum().tolist() == [280, 372, 279, 3]
    assert (checks["CO2 음수"] | checks["H2 음수"]).sum() == 408
    assert checks.any(axis=1).sum() == 609


def test_samples_match_model_table(samples, table):
    for col in ("sample_id", "sample_time", "process_cutoff", "split"):
        assert (samples[col].to_numpy() == table[col].to_numpy()).all(), col
    assert (samples["si"].to_numpy() == table["Si_target_pct"].to_numpy()).all()


def test_sample_id(samples):
    assert samples["sample_id"].is_unique
    assert samples["sample_id"].iloc[0] == samples["sample_time"].iloc[0].strftime("S%Y%m%d%H%M")
    with pytest.raises(ValueError):
        data.sample_id(["2013-01-01 04:40", "2013-01-01 04:40"])


def test_cutoff_is_at_least_one_hour_before_sample(samples):
    gap = samples["sample_time"] - samples["process_cutoff"]
    assert gap.min() >= pd.Timedelta("1h") and gap.max() < pd.Timedelta("2h")


def test_inputs_match_model_table(process, samples, table):
    x = hgb_inputs(process, samples["process_cutoff"])
    assert list(x.columns) == list(table.columns[5:]) and x.shape[1] == 230
    np.testing.assert_allclose(x, table[x.columns], rtol=0, atol=1e-9)


def test_inputs_do_not_use_values_after_cutoff(process):
    cutoff = pd.Timestamp("2015-06-01 12:00")
    changed = process.copy()
    changed.loc[changed.index > cutoff] = -999.0
    for make in (hgb_inputs, ridge_inputs):
        pd.testing.assert_frame_equal(make(process, [cutoff]), make(changed, [cutoff]))


def test_changed_channel_only_affects_windows_that_contain_it(process, samples):
    models = fit_models(samples, process)
    start, end = pd.Timestamp("2015-06-01 00:00"), pd.Timestamp("2015-06-01 23:00")
    changed = process.copy()
    changed.loc[start:end, "Tp4"] += 3000
    changed.loc[start:end, "Fb"] = np.nan
    cutoffs = samples.loc[samples["split"] == "test", "process_cutoff"]
    for name, memory in (("hgb", 168), ("ridge27", 4)):
        before, after = models[name](process, cutoffs), models[name](changed, cutoffs)
        touched = ((cutoffs >= start) & (cutoffs < end + pd.Timedelta(hours=memory))).to_numpy()
        assert np.isfinite(after).all()
        assert (before != after)[touched].any()
        np.testing.assert_allclose(before[~touched], after[~touched], rtol=0, atol=1e-9)


def test_training_years_do_not_leak(process, samples):
    """2014년 이후의 실측을 바꿔도 2013년만 학습한 추정은 그대로다."""
    later = samples["sample_time"].dt.year > 2013
    altered = samples.copy()
    altered.loc[later, "si"] = 9.9
    cutoffs = samples.loc[later, "process_cutoff"]
    a, b = (fit_models(s, process, (2013,)) for s in (samples, altered))
    for name in a:
        np.testing.assert_array_equal(a[name](process, cutoffs), b[name](process, cutoffs))


def test_hgb_error_range(predictions):
    """입력의 마지막 자리 차이로 성적이 조금 움직여 범위로 본다."""
    test = predictions[predictions["split"] == "test"]
    s = metrics.score(test["si"], test["hgb"])
    assert s["n"] == 6221
    assert 0.083 < s["mae"] < 0.085
    assert 315 <= s["big_error"] <= 340
    assert s["negative"] == 0
    assert metrics.score(test["si"], test["median"])["big_error"] == 368


def test_ridge_scores_by_year(predictions):
    p = predictions[(predictions["split"] == "test") & predictions["prior_si_ok"]]
    by_year = [metrics.score(g["si"], g["ridge27"]) for _, g in p.groupby(p["sample_time"].dt.year)]
    assert [s["n"] for s in by_year] == [4739, 1416]
    assert [round(s["mae"], 4) for s in by_year] == [0.0854, 0.1784]
    assert sum(s["negative"] for s in by_year) == 139


def test_predictions_are_blank_for_training_years(predictions):
    year = predictions["sample_time"].dt.year
    for m in ("median", "hgb", "ridge27"):
        assert (predictions[m].isna() == (year <= 2014)).all()
        assert (predictions[m + "_2013"].isna() == (year == 2013)).all()


def test_big_error_boundary():
    actual, predicted = [0.68, 0.28, 0.68, 0.5], [0.48, 0.48, 0.4799, 0.5]
    assert metrics.is_big_error(actual, predicted).tolist() == [False, False, True, False]


def test_block_bootstrap_is_repeatable():
    v, b = np.arange(12.0), np.repeat(list("abcd"), 3)
    first = metrics.block_bootstrap(v, b, 500)
    assert first == metrics.block_bootstrap(v, b, 500)
    assert first["lo"] < first["mean"] == 5.5 < first["hi"]
