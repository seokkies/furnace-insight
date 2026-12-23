"""합성 표로 조회 규칙을 보고, 실제 결과 표가 있으면 대표 시료의 값을 표와 맞춰 본다."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from furnace import data, store

CASE = "S201603010010"
UNSEARCHED = "S201401010110"
SI = 0.7391  # 다른 값과 겹치지 않아 응답에 새면 글자로 찾을 수 있다
T = pd.Timestamp

real = pytest.mark.skipif(
    not all(
        (data.OUTPUTS / f"{name}.parquet").exists()
        for name in ("0_si", "1_events", "2_restored", "2_sensor_verdict", "3_si_verdict", "4_neighbors", "4_neighbors_queries")
    ),
    reason="outputs 의 결과 표가 없다",
)


def write_tables(folder):
    def verdict(sample_id, time, cutoff, model, estimate, **more):
        row = {"sample_id": sample_id, "sample_time": T(time), "process_cutoff": T(cutoff), "model": model,
               "train_years": "2013-2014", "estimate": estimate, "low90": estimate - 0.2, "high90": estimate + 0.2,
               "verdict": "표시", "hold_rules": "", "hold_channels": "", "review_channels": "", "reason": "사유"}
        return row | more

    def event(event_id, flag, kind, start, end, channels):
        return {"event_id": event_id, "flag": flag, "kind": kind, "start": T(start), "end": T(end), "channels": channels}

    def case(sample_id, window, exclude_extreme, rank, si):
        return {"sample_id": sample_id, "window": window, "exclude_extreme": exclude_extreme, "rank": rank,
                "cand_start": T("2015-01-01 00:00"), "cand_end": T("2015-01-01 05:00"), "cand_sample_id": "S201501010630",
                "cand_sample_time": T("2015-01-01 06:30"), "cand_si": si, "distance": 0.5}

    def query(window, exclude_extreme, n_cases, similar, note=""):
        return {"sample_id": CASE, "window": window, "exclude_extreme": exclude_extreme, "sample_time": T("2016-03-01 00:10"),
                "si": SI, "n_cases": n_cases, "excluded": "Tp4" if exclude_extreme else "", "note": note, "similar": similar,
                "similar_covers": True, "recent": 0.5, "recent_covers": False, "random": 0.4, "random_covers": True, "in_eval": True}

    cells = [
        {"time": time, "channel": c, "observed": 10.0, "restored": np.nan, "tolerance": 1.0, "verdict": "사용",
         "reason": "이상 표시가 없다", "flags": "", "event_id": None}
        for time in pd.date_range("2016-02-29 20:00", periods=4, freq="h") for c in ("Fb", "Tp3", "Tp4")
    ]
    cells[2] |= {"observed": 3314.42, "restored": 306.25, "verdict": "대조 필요", "flags": "over_1500,out_of_range", "event_id": "over_1500_0001"}
    cells[5] |= {"observed": np.nan, "tolerance": np.nan, "verdict": "판단 보류", "flags": "missing"}
    tables = {
        "0_si": [{"sample_id": CASE, "sample_time": T("2016-03-01 00:10"), "si": SI},
                 {"sample_id": UNSEARCHED, "sample_time": T("2014-01-01 01:10"), "si": SI}],
        "1_events": [
            event("over_1500_0001", "over_1500", "단독", "2016-02-29 10:00", "2016-02-29 23:00", "Tp4"),
            event("out_of_range_0001", "out_of_range", "동시", "2016-02-29 10:00", "2016-03-01 02:00", "Tp4,Tp10"),
            event("any_0001", "any", "동시", "2016-02-29 10:00", "2016-03-01 02:00", "Tp4,Tp10"),
            event("jump_0001", "jump", "단독", "2015-01-01 00:00", "2015-01-01 00:00", "Tp1"),
        ],
        "2_sensor_verdict": cells,
        "3_si_verdict": [
            verdict(CASE, "2016-03-01 00:10", "2016-02-29 23:00", "ridge27", -0.16, verdict="보류", low90=np.nan,
                    hold_rules="추정 음수,모델 차이", review_channels="Tp4"),
            verdict(CASE, "2016-03-01 00:10", "2016-02-29 23:00", "hgb", 0.4351275749306103),
            verdict(UNSEARCHED, "2014-01-01 01:10", "2014-01-01 00:00", "hgb", 0.41, train_years="2013"),
        ],
        "4_neighbors": [case(CASE, 24, True, 2, 0.52), case(CASE, 24, True, 1, 0.5), case(CASE, 24, False, 1, 0.6),
                        case(CASE, 6, True, 1, 0.7)],
        "4_neighbors_queries": [query(24, True, 2, 0.51), query(24, False, 1, 0.6), query(6, True, 1, 0.7),
                                query(12, True, 0, np.nan, "거리 상한 안의 사례가 0건이다")],
    }
    for name, rows in tables.items():
        pd.DataFrame(rows).to_parquet(folder / f"{name}.parquet", index=False)


@pytest.fixture
def tables(tmp_path, monkeypatch):
    write_tables(tmp_path)
    monkeypatch.setattr(data, "OUTPUTS", tmp_path)
    return tmp_path


def ids(found):
    return [e["event_id"] for e in found["events"]]


def test_events_leave_out_any_unless_asked(tables):
    found = store.events()
    assert ids(found) == ["jump_0001", "out_of_range_0001", "over_1500_0001"]
    assert found["total"] == 3 and found["flag"] is None and "any" in found["counting"]
    assert ids(store.events(flag="any")) == ["any_0001"]
    assert ids(store.events(flag="jump")) == ["jump_0001"]


def test_events_filters(tables):
    # Tp1 이 Tp10 에 걸리면 안 된다
    assert ids(store.events(channel="Tp1")) == ["jump_0001"]
    assert ids(store.events(channel="Tp10")) == ["out_of_range_0001"]
    assert store.events(channel="Tp10")["events"][0]["channels"] == ["Tp4", "Tp10"]
    assert ids(store.events(kind="동시")) == ["out_of_range_0001"]
    # 양 끝을 포함해 겹치면 든다
    assert ids(store.events(start="2016-02-29T23:00")) == ["out_of_range_0001", "over_1500_0001"]
    assert ids(store.events(start="2016-02-29T23:01")) == ["out_of_range_0001"]
    assert ids(store.events(end="2016-02-29T09:59")) == ["jump_0001"]
    cut = store.events(limit=1)
    assert (cut["total"], cut["returned"]) == (3, 1)
    empty = store.events(start="2020-01-01")
    assert (empty["total"], empty["events"]) == (0, [])


@pytest.mark.parametrize(
    "bad",
    [{"channel": "Tp11"}, {"flag": "none"}, {"kind": "any"}, {"limit": 0}, {"limit": store.MAX_EVENTS + 1}, {"start": "어제"},
     {"start": ""}, {"start": "2016-02-30"}, {"start": "2016-03-01T00:00+09:00"}, {"start": pd.NaT},
     {"start": "2016-03-02", "end": "2016-03-01"}, {"channel": "Tp4' OR 1=1 --"}],
)
def test_events_reject_bad_conditions(tables, bad):
    with pytest.raises(store.BadQuery):
        store.events(**bad)


def test_sample_and_comparison(tables):
    s = store.sample(CASE)
    assert s["sample_time"] == datetime(2016, 3, 1, 0, 10)
    hgb, ridge = s["models"]
    assert (hgb["model"], hgb["estimate"]) == ("hgb", 0.4351275749306103)
    assert ridge["low90"] is None and ridge["hold_rules"] == ["추정 음수", "모델 차이"] and hgb["hold_rules"] == []
    c = store.comparison(CASE)
    assert c["models"] == s["models"]
    assert c["model_gap"] == 0.4351275749306103 + 0.16
    assert store.comparison(UNSEARCHED)["model_gap"] is None


def test_actual_is_hidden_until_revealed(tables):
    for call in (store.sample, store.comparison, store.neighbors):
        hidden, shown = call(CASE), call(CASE, reveal=True)
        assert hidden["si_revealed"] is False and "si" not in hidden and str(SI) not in str(hidden)
        assert "error" not in str(hidden) and "covers" not in str(hidden)
        assert shown["si_revealed"] is True and shown["si"] == SI
    assert [m["error"] for m in store.comparison(CASE, reveal=True)["models"]] == [0.4351275749306103 - SI, -0.16 - SI]


def test_unknown_and_malformed_samples(tables):
    for call in (store.sample, store.comparison, store.neighbors):
        with pytest.raises(store.NotFound):
            call("S209901010000")
        for bad in ("", "201603010010", "S2016", CASE + "\n", "S٢٠١٦٠٣٠١٠٠١٠"):
            with pytest.raises(store.BadQuery):
                call(bad)


def test_neighbors(tables):
    n = store.neighbors(CASE)
    assert [(c["rank"], c["cand_si"]) for c in n["cases"]] == [(1, 0.5), (2, 0.52)]
    assert (n["query_start"], n["query_end"]) == (datetime(2016, 2, 29, 0), datetime(2016, 2, 29, 23))
    assert (n["searched"], n["n_cases"], n["excluded"], n["similar"]) == (True, 2, ["Tp4"], 0.51)
    assert [c["cand_si"] for c in store.neighbors(CASE, exclude_extreme=False)["cases"]] == [0.6]
    assert [c["cand_si"] for c in store.neighbors(CASE, window=6)["cases"]] == [0.7]
    # 찾았는데 없는 것과 찾아 두지 않은 것을 가른다
    none = store.neighbors(CASE, window=12)
    assert none["searched"] and none["cases"] == [] and none["similar"] is None and none["note"]
    assert store.neighbors(UNSEARCHED)["searched"] is False
    with pytest.raises(store.BadQuery):
        store.neighbors(CASE, window=7)


def test_evidence(tables):
    e = store.evidence("2016-02-29T20:00", "2016-02-29T21:00", ["Tp4", "Fb"])
    assert [(r["time"].hour, r["channel"]) for r in e["rows"]] == [(20, "Tp4"), (20, "Fb"), (21, "Tp4"), (21, "Fb")]
    hot, fine, empty, _ = e["rows"]
    assert (hot["observed"], hot["restored"], hot["flags"]) == (3314.42, 306.25, ["over_1500", "out_of_range"])
    assert fine["restored"] is None and fine["flags"] == []
    assert empty["observed"] is None and empty["tolerance"] is None
    assert store.evidence("2016-02-29", "2016-03-01")["returned"] == 12
    assert store.evidence("2020-01-01", "2020-01-08")["rows"] == []  # 168시간까지
    for bad in [("2020-01-01", "2020-01-08T01:00"), ("2020-01-02", "2020-01-01"), ("2020-01-01", None)]:
        with pytest.raises(store.BadQuery):
            store.evidence(*bad)
    for channels in ([], ["Tp4", "Si"]):
        with pytest.raises(store.BadQuery):
            store.evidence("2016-02-29", "2016-03-01", channels)


def test_missing_table_is_named(tables):
    (tables / "0_si.parquet").unlink()
    store.sample(CASE)
    with pytest.raises(FileNotFoundError, match="0_si.parquet"):
        store.sample(CASE, reveal=True)


@real
def test_real_tables_keep_their_promises():
    read = lambda name: pd.read_parquet(data.OUTPUTS / f"{name}.parquet")
    verdict, cases = read("3_si_verdict"), read("4_neighbors")
    assert not verdict.duplicated(["sample_id", "model"]).any()
    assert not {"si", "error"} & set(verdict)
    assert (cases["cand_sample_time"] < cases["query_start"]).all()
    assert set(read("4_neighbors_queries")["sample_id"]) <= set(verdict["sample_id"])
    key = ["time", "channel"]
    both = read("2_sensor_verdict").merge(read("2_restored"), on=key, suffixes=("", "_table"))
    assert both["restored"].equals(both["restored_table"].where(both["offered"]))
