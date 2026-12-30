"""합성 표로 조회 규칙을 보고, 실제 결과 표가 있으면 대표 시료의 값을 표와 맞춰 본다."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from furnace import data, store
from furnace.events import group_events

CASE = "S201603010010"
UNSEARCHED = "S201401010110"
SI = 0.7391  # 다른 값과 겹치지 않아 응답에 새면 글자로 찾을 수 있다
T = pd.Timestamp

real = pytest.mark.skipif(
    not all(
        (data.OUTPUTS / f"{name}.parquet").exists()
        for name in ("0_si", "0_predictions", "1_events", "1_flags", "2_restored", "2_sensor_verdict", "3_si_verdict", "4_neighbors", "4_neighbors_queries")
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

    def flag(name, channel, start, end):
        return [{"time": t, "channel": channel, "flag": name} for t in pd.date_range(start, end, freq="h")]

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
        "0_predictions": [{"sample_id": CASE, "si": SI, "median": 0.6}, {"sample_id": UNSEARCHED, "si": SI, "median": np.nan}],
        "1_events": [
            event("over_1500_0001", "over_1500", "단독", "2016-02-29 10:00", "2016-02-29 23:00", "Tp4"),
            event("out_of_range_0001", "out_of_range", "동시", "2016-02-29 10:00", "2016-03-01 02:00", "Tp4,Tp10"),
            event("any_0001", "any", "동시", "2016-02-29 10:00", "2016-03-01 02:00", "Tp4,Tp10"),
            event("jump_0001", "jump", "단독", "2015-01-01 00:00", "2015-01-01 00:00", "Tp1"),
        ],
        "1_flags": [
            *flag("over_1500", "Tp4", "2016-02-29 10:00", "2016-02-29 23:00"), *flag("out_of_range", "Tp4", "2016-02-29 10:00", "2016-03-01 02:00"),
            *flag("out_of_range", "Tp10", "2016-03-01 00:00", "2016-03-01 02:00"), *flag("jump", "Tp1", "2015-01-01", "2015-01-01"),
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


def test_events_until_groups_only_what_was_known(tables):
    """Tt1 과 Tt2 는 22시까지는 한 시각만 겹쳐 따로이고, 29시까지 이어진 뒤에야 한 사건이 된다."""
    marks = [(0, "Tt1"), (1, "Tt1"), (2, "Tt1"), (5, "Tt1"), *((h, "Tt2") for h in range(20, 30)), *((h, "Tt1") for h in range(22, 30))]
    start = T("2015-03-01")
    flags = pd.DataFrame([{"time": start + pd.Timedelta(hours=h), "channel": c, "flag": "jump"} for h, c in marks])
    flags.to_parquet(tables / "1_flags.parquet", index=False)
    found = store.events_until(start + pd.Timedelta("2h"), start + pd.Timedelta("22h"))
    assert [(e["start"].hour, e["end"].hour, e["channels"], e["kind"]) for e in found] == [
        (22, 22, ["Tt1"], "단독"), (20, 22, ["Tt2"], "단독"), (5, 5, ["Tt1"], "단독"), (0, 2, ["Tt1"], "단독")]
    assert "event_id" not in found[0]
    later, = store.events_until(start + pd.Timedelta("7h"), start + pd.Timedelta("29h"))
    assert (later["channels"], later["kind"]) == (["Tt1", "Tt2"], "동시")
    assert store.events_until(start + pd.Timedelta("7h"), start + pd.Timedelta("19h")) == []
    assert store.events_until(T("2014-01-01"), T("2014-01-02")) == []


def test_evidence(tables):
    e = store.evidence("2016-02-29T20:00", "2016-02-29T21:00", ["Tp4", "Fb"])
    assert [(r["time"].hour, r["channel"]) for r in e["rows"]] == [(20, "Tp4"), (20, "Fb"), (21, "Tp4"), (21, "Fb")]
    hot, fine, empty, _ = e["rows"]
    assert (hot["observed"], hot["restored"], hot["flags"]) == (3314.42, 306.25, ["over_1500", "out_of_range"])
    assert fine["restored"] is None and fine["flags"] == []
    assert empty["observed"] is None and empty["tolerance"] is None
    assert store.evidence("2016-02-29", "2016-03-01")["returned"] == 12
    for channels in ([], ["Tp4", "Si"]):
        with pytest.raises(store.BadQuery):
            store.evidence("2016-02-29", "2016-03-01", channels)
    hours = pd.date_range("2020-01-01", "2020-01-08 01:00", freq="h")
    cell = pd.read_parquet(tables / "2_sensor_verdict.parquet").iloc[[0]]
    pd.concat([cell.assign(time=t) for t in hours]).to_parquet(tables / "2_sensor_verdict.parquet", index=False)
    assert store.evidence("2020-01-01", "2020-01-08")["returned"] == 169  # 간격 168시간까지 받고 양 끝을 모두 준다
    for bad in [("2020-01-01", "2020-01-08T01:00"), ("2020-01-02", "2020-01-01"), ("2020-01-01", None)]:
        with pytest.raises(store.BadQuery):
            store.evidence(*bad)


def test_missing_table_is_named(tables):
    (tables / "0_si.parquet").unlink()
    store.sample(CASE)
    with pytest.raises(FileNotFoundError, match="0_si.parquet"):
        store.sample(CASE, reveal=True)


@real
def test_real_events_until_matches_grouping_everything_known():
    """창에 닿는 덩어리만 묶은 결과가 기준 시각까지의 표시를 통째로 묶은 것과 같다."""
    flags = pd.read_parquet(data.OUTPUTS / "1_flags.parquet")
    for end in (T("2014-03-05 12:00"), T("2014-08-26 06:00")):
        start = end - pd.Timedelta("23h")
        known = group_events(flags[flags["time"] <= end])
        known = known[(known["flag"] != "any") & (known["end"] >= start)]
        expected = sorted((e.flag, e.kind, e.start, e.end, e.channels) for e in known.itertuples())
        assert sorted((e["flag"], e["kind"], e["start"], e["end"], ",".join(e["channels"])) for e in store.events_until(start, end)) == expected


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


def test_screen_numbers_cells_from_the_start_and_counts_scores(tables):
    def add(name, rows):
        path = tables / f"{name}.parquet"
        pd.concat([pd.read_parquet(path), pd.DataFrame(rows)]).to_parquet(path, index=False)

    cell = {"observed": 0.0, "verdict": "판단 보류", "reason": "송풍 정지로 본 시각이다"}
    add("2_sensor_verdict", [cell | {"time": T("2016-03-01 01:00"), "channel": c} for c in ("R", "Fb")]
        + [cell | {"time": T("2014-12-31 23:00"), "channel": "Fb"}])
    sample = {"model": "hgb", "low90": 0.5, "high90": 1.0, "hold_rules": "", "hold_channels": "", "review_channels": ""}
    add("3_si_verdict", [sample | {"sample_id": "S201602291010", "sample_time": T("2016-02-29 10:10"), "estimate": 0.5, "verdict": "보류", "hold_channels": "Tp8", "review_channels": "Tp1"},
                         sample | {"sample_id": "S201602290810", "sample_time": T("2016-02-29 08:10"), "estimate": 0.48, "verdict": "표시"}])
    add("0_predictions", [{"sample_id": "S201602291010", "si": 0.8, "median": 0.5}, {"sample_id": "S201602290810", "si": 0.68, "median": 0.47}])

    got = store.screen()
    tp4, fb = got["channels"].index("Tp4"), got["channels"].index("Fb")
    assert got["start"] == T("2016-02-29 20:00") and got["hours"] == 6 and "R" not in got["channels"]
    assert got["cells"] == [[0, tp4, 1], [1, tp4, 2], [5, fb, 2]] and got["stops"] == [5]
    assert [s["id"] for s in got["samples"]] == ["S201602290810", "S201602291010", CASE]
    assert [(s["hold_channels"], s["review_channels"]) for s in got["samples"][:2]] == [([], []), (["Tp8"], ["Tp1"])]
    # 0.68 과 0.48 의 차이는 딱 0.20 이라 큰 오류가 아니다
    assert got["scores"] == {"samples": 3, "missed": 2, "baseline_missed": 2, "high": 1, "high_missed": 1,
                             "usual": 2, "usual_missed": 1, "shown": 2, "held": 1}


@pytest.mark.parametrize("table, spoil, cause", [
    ("0_predictions", lambda t: t[t["sample_id"] != CASE], "baseline"),
    ("0_predictions", lambda t: t.assign(median=np.nan), "baseline"),
    ("3_si_verdict", lambda t: t.assign(estimate=np.nan), "si_verdict"),
])
def test_screen_names_the_table_that_lacks_a_sample(tables, table, spoil, cause):
    path = tables / f"{table}.parquet"
    spoil(pd.read_parquet(path)).to_parquet(path, index=False)
    with pytest.raises(store.NotFound, match=f"{CASE}.* {cause} 단계") as caught:
        store.screen()
    assert str(SI) not in str(caught.value)


@real
def test_screen_matches_the_tables():
    got = store.screen()
    cells = pd.read_parquet(data.OUTPUTS / "2_sensor_verdict.parquet")
    cells = cells[cells["time"] >= "2015-01-01"]
    marked = cells[(cells["verdict"] != "사용") & (cells["channel"] != "R")]
    back = {(got["start"] + pd.Timedelta(hours=h), got["channels"][c], got["verdicts"][v]) for h, c, v in got["cells"]}
    assert len(got["cells"]) == len(marked)
    assert back == set(zip(marked["time"], marked["channel"], marked["verdict"]))
    assert got["hours"] == cells["time"].nunique() and len(got["channels"]) == 26
    stops = cells.loc[cells["reason"].str.contains("송풍 정지"), "time"].unique()
    assert [got["start"] + pd.Timedelta(hours=h) for h in got["stops"]] == sorted(stops)
    times = [s["time"] for s in got["samples"]]
    assert times == sorted(times)
    assert got["scores"] == {"samples": 6221, "missed": 325, "baseline_missed": 368, "high": 129, "high_missed": 124,
                             "usual": 6092, "usual_missed": 201, "shown": 5440, "held": 781}
