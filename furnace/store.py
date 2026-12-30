"""outputs 의 결과 표를 DuckDB 로 읽는 조회 함수. API와 보고서가 이 함수로 숫자를 얻는다.

events      이상 사건 목록
events_until  어느 시각까지의 표시만으로 다시 묶은 사건
sample      시료 하나의 모델별 추정, 구간, 판정
comparison  sample 에 모델 간 차이를 더한 것. 실측을 공개하면 오차도 붙는다
neighbors   시료와 비슷했던 과거 사례
evidence    시각×채널의 기록, 복원값, 센서 판정
screen      평가 기간 전체의 센서 판정, 시료별 추정, 전체 성적

실측 Si 는 reveal=True 일 때만 낸다. 숨길 때는 si 와 error 키 자체가 없고 si_revealed 가 False 다.
값은 반올림하지 않으며 빈 값과 NaN 은 None, 시각은 datetime, 쉼표로 이은 열은 목록으로 돌려준다.
"""
import math
import re
from datetime import datetime, timedelta

import duckdb
import pandas as pd

from furnace import data, metrics
from furnace.events import ANY, group_events
from furnace.neighbors import WINDOWS
from furnace.sensor_verdict import CAUTION, CHECK, FLAGS, HOLD, USE
from furnace.si_eval import HIGH_SI
from furnace.si_verdict import SHOWN, WITHHELD

KINDS = ("단독", "동시")
MAX_EVENTS = 1000
MAX_HOURS = 168  # evidence 의 start 와 end 간격 상한. 양 끝을 넣어 169시각, 27채널이면 4,563행이다
EVAL_START = datetime(2015, 1, 1)
LISTS = {"channels", "hold_rules", "hold_channels", "review_channels", "flags", "excluded"}


class BadQuery(ValueError):
    """조회 조건이 잘못됐다."""


class NotFound(LookupError):
    """그런 시료가 없다."""


def _clean(name, value):
    if name in LISTS:
        return [v.strip() for v in (value or "").split(",") if v.strip()]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _rows(sql, table, *params):
    """sql 의 {t} 자리에 outputs/<table>.parquet 을 놓고 읽는다."""
    path = data.OUTPUTS / f"{table}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"outputs/{path.name} 이 없다. 그 표를 만드는 단계를 먼저 실행해야 한다")
    with duckdb.connect() as con:
        found = con.execute(sql.format(t="read_parquet(?)"), [str(path), *params])
        names = [c[0] for c in found.description]
        return [{n: _clean(n, v) for n, v in zip(names, row)} for row in found.fetchall()]


def _time(value, name):
    try:
        t = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise BadQuery(f"{name} 은 2016-03-01T00:00 같은 ISO 시각이어야 한다") from None
    if pd.isna(t) or t.tzinfo is not None:
        raise BadQuery(f"{name} 은 시간대 없는 시각이어야 한다. 기록 시각에 시간대 표시가 없다")
    return t


def _period(start, end):
    if start is not None and end is not None and start > end:
        raise BadQuery("start 가 end 보다 늦다")


def _one_of(value, allowed, name):
    if value not in allowed:
        raise BadQuery(f"{name} 은 {', '.join(map(str, allowed))} 중 하나여야 한다")


def _verdicts(sample_id):
    if not re.fullmatch(r"S[0-9]{12}", sample_id):
        raise BadQuery("sample_id 는 S201603010010 처럼 S 와 숫자 12자리다")
    rows = _rows(
        "SELECT sample_id, sample_time, process_cutoff, model, train_years, estimate, low90, high90, verdict,"
        " hold_rules, hold_channels, review_channels, reason FROM {t} WHERE sample_id = ? ORDER BY model",
        "3_si_verdict", sample_id,
    )
    if not rows:
        raise NotFound(f"{sample_id} 는 Si 판정표에 없는 시료다")
    return rows


def _actual(sample_id, reveal):
    if not reveal:
        return {"si_revealed": False}
    rows = _rows("SELECT si FROM {t} WHERE sample_id = ?", "0_si", sample_id)
    return {"si_revealed": True, "si": rows[0]["si"] if rows else None}


def events(start=None, end=None, channel=None, flag=None, kind=None, limit=100):
    """[start, end] 와 겹치는 사건을 이른 순으로 limit 건까지. total 은 자르기 전 건수다.

    flag 를 주지 않으면 사유별 사건만 센다. 같은 표시를 다시 묶은 any 행을 섞으면 두 번 세게 된다.
    """
    start = None if start is None else _time(start, "start")
    end = None if end is None else _time(end, "end")
    _period(start, end)
    if channel is not None:
        _one_of(channel, data.CHANNELS, "channel")
    if flag is not None:
        _one_of(flag, [*FLAGS, ANY], "flag")
    if kind is not None:
        _one_of(kind, KINDS, "kind")
    if not 1 <= limit <= MAX_EVENTS:
        raise BadQuery(f"limit 은 1~{MAX_EVENTS} 이어야 한다")

    where, params = ["flag <> ?" if flag is None else "flag = ?"], [flag or ANY]
    for condition, value in [
        ('"end" >= ?', start),
        ('"start" <= ?', end),
        ("list_contains(string_split(channels, ','), ?)", channel),
        ("kind = ?", kind),
    ]:
        if value is not None:
            where.append(condition)
            params.append(value)
    where = " AND ".join(where)
    total = _rows(f"SELECT count(*) AS n FROM {{t}} WHERE {where}", "1_events", *params)[0]["n"]
    rows = _rows(
        f'SELECT * FROM {{t}} WHERE {where} ORDER BY "start", event_id LIMIT ?', "1_events", *params, limit
    )
    if flag is None:
        counting = "사유별로 따로 묶은 사건. 한 시각이 여러 사유로 세어질 수 있고, 사유를 가리지 않은 묶음(any)은 뺐다"
    elif flag == ANY:
        counting = "사유를 가리지 않고 묶은 사건. 사유별 사건 수와 더하지 않는다"
    else:
        counting = f"사유 {flag} 하나로 묶은 사건"
    return {"flag": flag, "counting": counting, "total": total, "returned": len(rows), "events": rows}


def events_until(start, end):
    """[start, end] 와 겹치는 사유별 사건을 end 까지의 표시만으로 다시 묶어 늦게까지 이어진 것부터 돌려준다.

    1_events 는 end 뒤의 표시까지 넣어 묶은 표라 사건이 달리 나뉠 수 있다. 그래서 event_id 는 붙이지 않는다.
    """
    flags = pd.DataFrame(_rows("SELECT time, channel, flag FROM {t} WHERE time <= ? ORDER BY time", "1_flags", end), columns=["time", "channel", "flag"])
    flags["time"] = pd.to_datetime(flags["time"])
    stretch = flags["time"].diff().gt(data.HOUR).cumsum()  # 사건은 표시가 전혀 없는 시각을 건너지 않으므로 창에 닿는 덩어리만 묶는다
    flags = flags[flags.groupby(stretch)["time"].transform("max") >= start]
    if flags.empty:
        return []
    found = group_events(flags)
    found = found[(found["flag"] != ANY) & (found["end"] >= start)].sort_values(["end", "start"], ascending=False, kind="stable")
    return [{k: _clean(k, v) for k, v in r.items()} for r in found[["flag", "kind", "start", "end", "channels"]].to_dict("records")]


def sample(sample_id, reveal=False):
    """시료 하나의 모델별 추정, 90% 구간, 판정, 사유."""
    rows = _verdicts(sample_id)
    shared = ("sample_id", "sample_time", "process_cutoff")
    return {
        **{k: rows[0][k] for k in shared},
        **_actual(sample_id, reveal),
        "models": [{k: v for k, v in r.items() if k not in shared} for r in rows],
    }


def comparison(sample_id, reveal=False):
    """sample 에 부스팅과 릿지의 차이(model_gap)를 더한다. error 는 추정에서 실측을 뺀 값이다."""
    out = sample(sample_id, reveal)
    estimate = {m["model"]: m["estimate"] for m in out["models"]}
    pair = estimate.get("hgb"), estimate.get("ridge27")
    out["model_gap"] = None if None in pair else abs(pair[0] - pair[1])
    if reveal:
        for m in out["models"]:
            m["error"] = None if None in (m["estimate"], out["si"]) else m["estimate"] - out["si"]
    return out


def neighbors(sample_id, window=24, exclude_extreme=True, reveal=False):
    """미리 찾아 둔 유사 사례 최대 5건. 사례의 cand_si 는 질의 창보다 앞선 기록이라 늘 보인다.

    similar 와 recent 는 유사 사례와 직전 5건의 Si 중앙값이다.
    찾아 두지 않은 시료는 searched 가 False 다. 찾았는데 사례가 없는 것과 다르다.
    """
    _one_of(window, WINDOWS, "window")
    known = _verdicts(sample_id)[0]
    key = (sample_id, window, exclude_extreme)
    where = 'WHERE sample_id = ? AND "window" = ? AND exclude_extreme = ?'
    # *_covers 열은 실측이 사례 범위에 드는지를 적은 것이라 읽지 않는다
    query = _rows(
        f'SELECT n_cases, excluded, note, "similar", recent FROM {{t}} {where}', "4_neighbors_queries", *key
    )
    cases = _rows(
        "SELECT rank, cand_start, cand_end, cand_sample_id, cand_sample_time, cand_si, distance"
        f" FROM {{t}} {where} ORDER BY rank", "4_neighbors", *key,
    )
    missing = {"n_cases": 0, "excluded": [], "note": "유사 사례를 찾아 둔 시료가 아니다", "similar": None, "recent": None}
    return {
        "sample_id": sample_id,
        "sample_time": known["sample_time"],
        "window": window,
        "exclude_extreme": exclude_extreme,
        "query_start": known["process_cutoff"] - timedelta(hours=window - 1),
        "query_end": known["process_cutoff"],
        **_actual(sample_id, reveal),
        "searched": bool(query),
        **(query[0] if query else missing),
        "cases": cases,
    }


def evidence(start, end, channels=None):
    """[start, end] 의 시각×채널 근거. channels 를 주지 않으면 27열 전부다.

    restored 는 기록 대신 쓰라고 제공하는 칸에만 있다. tolerance 는 복원 추정의 허용 폭,
    flags 는 그 칸에 붙은 이상 표시다.
    """
    start, end = _time(start, "start"), _time(end, "end")
    _period(start, end)
    if end - start > timedelta(hours=MAX_HOURS):
        raise BadQuery(f"시각 범위는 {MAX_HOURS}시간까지다")
    channels = list(data.CHANNELS if channels is None else channels)
    if not channels:
        raise BadQuery("channels 가 비었다")
    for c in channels:
        _one_of(c, data.CHANNELS, "channel")
    rows = _rows(
        "SELECT time, channel, observed, restored, tolerance, verdict, reason, flags, event_id FROM {t}"
        " WHERE time BETWEEN ? AND ? AND list_contains(?, channel) ORDER BY time, list_position(?, channel)",
        "2_sensor_verdict", start, end, channels, channels,
    )
    return {"start": start, "end": end, "channels": channels, "returned": len(rows), "rows": rows}


def screen():
    """평가 기간(2015~16년) 전체를 한 번에. 시각은 start 부터 센 시간 번호, 채널과 판정은 목록의 번호다.

    cells 는 "사용"이 아닌 칸만, samples 는 부스팅 추정만 담는다. 실측은 scores 의 건수를 세는 데만 쓴다.
    """
    verdicts = [CAUTION, CHECK, HOLD]
    span = _rows("SELECT min(time) AS first, max(time) AS last FROM {t} WHERE time >= ?", "2_sensor_verdict", EVAL_START)[0]
    if span["first"] is None:
        raise NotFound("센서 판정표에 평가 기간의 기록이 없다")
    start = span["first"]
    marked = _rows(
        "SELECT time, channel, verdict, contains(reason, '송풍 정지') AS stop FROM {t}"
        " WHERE time >= ? AND verdict <> ? ORDER BY time, list_position(?, channel)",
        "2_sensor_verdict", EVAL_START, USE, data.SENSORS,
    )
    hour = lambda t: (t - start) // timedelta(hours=1)
    samples = _rows(
        "SELECT sample_id AS id, sample_time AS time, estimate, low90, high90, verdict, hold_rules, hold_channels, review_channels"
        " FROM {t} WHERE model = 'hgb' AND sample_time >= ? ORDER BY sample_time",
        "3_si_verdict", EVAL_START,
    )
    actual = {r["sample_id"]: r for r in _rows("SELECT sample_id, si, median FROM {t}", "0_predictions")}
    known = [actual.get(s["id"], {}) for s in samples]
    for s, r in zip(samples, known):
        if s["estimate"] is None:
            raise NotFound(f"Si 판정표의 {s['id']} 추정이 비어 있다. si_verdict 단계를 다시 실행해야 한다")
        if r.get("si") is None or r.get("median") is None:
            raise NotFound(f"기준 모델 추정표에 {s['id']} 가 없거나 값이 비어 있다. baseline 단계를 다시 실행해야 한다")
    si = pd.Series([r["si"] for r in known], dtype=float)
    missed = metrics.is_big_error(si, [s["estimate"] for s in samples])
    high = (si >= HIGH_SI).to_numpy()
    held = [s["verdict"] for s in samples]
    return {
        "start": start,
        "hours": hour(span["last"]) + 1,
        "channels": data.SENSORS,
        "verdicts": verdicts,
        "cells": [[hour(m["time"]), data.SENSORS.index(m["channel"]), verdicts.index(m["verdict"])] for m in marked if m["channel"] in data.SENSORS],
        "stops": sorted({hour(m["time"]) for m in marked if m["stop"]}),
        "samples": samples,
        "scores": {
            "samples": len(samples),
            "missed": int(missed.sum()),
            "baseline_missed": int(metrics.is_big_error(si, [r["median"] for r in known]).sum()),
            "high": int(high.sum()),
            "high_missed": int(missed[high].sum()),
            "usual": int((~high).sum()),
            "usual_missed": int(missed[~high].sum()),
            "shown": held.count(SHOWN),
            "held": held.count(WITHHELD),
        },
    }
