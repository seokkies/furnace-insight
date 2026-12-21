"""과거 유사 사례 검색. 실행: python -m furnace.neighbors

시료(또는 시각) 직전 6·12·24시간의 공정 27열과 비슷한 과거 구간을 최대 5건 찾고, 그 구간 뒤에 나온 Si 를 붙인다.

창      시료 시각의 process_cutoff 에서 끝나는 공정 W행. 후보도 과거 시료마다 같은 방식으로 자른다
시간    후보 창의 끝과 후보의 Si 시료 시각이 모두 질의 창의 첫 행보다 앞서야 한다
거리    2013년 평균·표준편차로 표준화한 차이의 제곱평균제곱근. 1이면 채널마다 평균 1 표준편차쯤 다르다
순서    같은 시각끼리 맞댄 거리로 서로 겹치지 않는 40개를 추리고, 띠 제한 DTW 거리로 다시 세운다
상한    2014년 시료와 무작위 과거 창의 DTW 거리 하위 5%. 넘는 후보는 빼고, 모자라면 적게 돌려준다

거리는 파형이 닮은 정도일 뿐 같은 결과가 나올 확률이 아니다. 질의 시료의 실측 Si 는 검색에 쓰지 않는다.

outputs/4_neighbors.parquet          검색 결과. 한 행이 사례 하나
outputs/4_neighbors_queries.parquet  질의별 건수, 제외 채널, 세 비교 대상의 중앙값
outputs/4_summary.json               정의, 상한, 비교 결과, 대표 시료
outputs/4_timing.json                조회 시간(실행마다 달라 따로 둔다)
"""
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from furnace import data, metrics

WINDOWS = (6, 12, 24)
TOP_K = 5
SHORTLIST = 40
MARGIN = 2.0  # 2013년 범위를 이만큼(표준편차) 더 벗어나면 극단값. 0이면 2014년 24시간 창의 절반이 걸린다
MIN_CHANNELS = 14  # 27열의 절반을 넘게 남겨야 검색한다
CAP_QUANTILE, CAP_DRAWS = 0.05, 20
EVAL_STEP = 4  # 2015~16년 시료를 시각 순으로 놓고 4건마다 1건
CASE = "S201603010010"


def band(window):
    """DTW 가 시각을 앞뒤로 어긋나게 맞댈 수 있는 폭(시간): 6·12·24시간 창에서 1·2·4."""
    return max(1, window // 6)


def dtw(query, cands, r):
    """query (W, C) 와 cands (n, W, C) 사이의 띠 제한 DTW 거리 n개.

    칸 비용은 채널 평균 제곱차, 거리는 sqrt(경로 비용 합 / W). 대각선 경로가 같은 시각끼리 맞댄
    거리이므로 DTW 거리는 그보다 크지 않다.
    """
    w = len(query)
    cost = np.full((w + 1, w + 1, len(cands)), np.inf)
    cost[0, 0] = 0
    for i in range(w):
        lo, hi = max(0, i - r), min(w, i + r + 1)
        step = ((cands[:, lo:hi] - query[i]) ** 2).mean(axis=2)
        for j in range(lo, hi):
            best = np.minimum(np.minimum(cost[i, j], cost[i, j + 1]), cost[i + 1, j])
            cost[i + 1, j + 1] = step[:, j - lo] + best
    return np.sqrt(cost[w, w] / w)


def build_index(process, samples, caps=None):
    """검색에 쓰는 배열 묶음. caps 를 주지 않으면 2014년 시료로 거리 상한을 계산한다."""
    train = process[process.index.year == 2013]
    mean, std = train.mean(), train.std(ddof=0)
    s = samples.sort_values("sample_time", ignore_index=True)
    index = {
        "first": process.index[0],
        "rows": len(process),
        "channels": np.array(process.columns),
        "z": ((process - mean) / std).to_numpy(),
        "extreme": ((process > train.max() + MARGIN * std) | (process < train.min() - MARGIN * std)).to_numpy(),
        "sample_id": s["sample_id"].to_numpy(),
        "sample_time": s["sample_time"].to_numpy(),
        "si": s["si"].to_numpy(),
        "end": process.index.get_indexer(s["process_cutoff"]),
    }
    index["caps"] = caps or {w: distance_cap(index, w) for w in WINDOWS}
    return index


def load_index():
    return build_index(data.load_process(), data.load_samples())


def query_window(index, query, window):
    """시료 키나 시각 → (창 첫 행, 마지막 행, 쓸 수 있는 후보 수). 시각을 주면 그때 시료가 나왔다고 본다."""
    if isinstance(query, str) and query.startswith("S"):
        query = pd.to_datetime(query[1:], format="%Y%m%d%H%M")
    end = int((data.process_cutoff(pd.Series([pd.Timestamp(query)])).iloc[0] - index["first"]) / data.HOUR)
    start = end - window + 1
    if start < 0 or end >= index["rows"]:
        raise ValueError("질의 창이 공정 기록 기간을 벗어난다")
    # 후보의 시료 시각은 후보 창의 끝보다 1시간 이상 늦다. 시료 시각만 앞서면 창도 앞선다.
    return start, end, int(np.searchsorted(index["sample_time"], time_at(index, start), side="left"))


def time_at(index, row):
    return np.datetime64(index["first"] + row * data.HOUR)


def used_channels(index, start, end, exclude_extreme=True):
    if not exclude_extreme:
        return np.ones(len(index["channels"]), bool)
    return ~index["extreme"][start : end + 1].any(axis=0)


def windows_at(index, ends, window, keep):
    return index["z"][np.asarray(ends)[:, None] + np.arange(1 - window, 1)][:, :, keep]


def separate(ends, window, limit):
    """앞에서부터 보며 이미 고른 창과 겹치지 않는 것만 limit 개까지 고른다. 돌려주는 값은 위치."""
    picked = []
    for i, e in enumerate(ends):
        if all(abs(e - ends[j]) >= window for j in picked):
            picked.append(i)
            if len(picked) == limit:
                break
    return np.array(picked, int)


def search(index, query, window=24, exclude_extreme=True, top_k=TOP_K, shortlist=SHORTLIST):
    """유사 사례를 최대 top_k 건 돌려준다.

    cases 는 rank, start, end, sample_id, sample_time, si, distance. 모자라면 note 에 이유를 적는다.
    """
    start, end, n = query_window(index, query, window)
    keep = used_channels(index, start, end, exclude_extreme)
    out = {
        "window": window,
        "start": pd.Timestamp(time_at(index, start)),
        "end": pd.Timestamp(time_at(index, end)),
        "excluded": index["channels"][~keep].tolist(),
        "cap": index["caps"][window],
        "cases": pd.DataFrame(columns=["rank", "start", "end", "sample_id", "sample_time", "si", "distance"]),
        "note": "",
    }
    if keep.sum() < MIN_CHANNELS:
        out["note"] = f"극단값 채널을 빼면 {keep.sum()}열만 남아 검색하지 않았다"
        return out
    pool = np.flatnonzero(index["end"][:n] >= window - 1)
    if len(pool) == 0:
        out["note"] = "질의보다 앞선 사례가 없다"
        return out

    z, ends = index["z"][:, keep], index["end"][pool]
    total = np.zeros(len(pool))
    for k in range(window):
        diff = z[ends - k] - z[end - k]
        total += np.einsum("ij,ij->i", diff, diff)
    near = np.argsort(total, kind="stable")
    near = near[separate(ends[near], window, shortlist)]

    distance = dtw(z[start : end + 1], windows_at(index, ends[near], window, keep), band(window))
    order = np.argsort(distance, kind="stable")
    order = order[distance[order] <= out["cap"]][:top_k]
    rows = pool[near[order]]
    out["cases"] = pd.DataFrame(
        {
            "rank": np.arange(1, len(rows) + 1),
            "start": index["first"] + (index["end"][rows] - window + 1) * data.HOUR,
            "end": index["first"] + index["end"][rows] * data.HOUR,
            "sample_id": index["sample_id"][rows],
            "sample_time": index["sample_time"][rows],
            "si": index["si"][rows],
            "distance": distance[order],
        }
    )
    if len(rows) < top_k:
        out["note"] = f"거리 상한 {out['cap']:.2f} 안의 사례가 {len(rows)}건이다"
    return out


def distance_cap(index, window, seed=42):
    """2014년 시료(4건마다 1건)와 그보다 앞선 무작위 창 20개의 DTW 거리 하위 5%. Si 는 쓰지 않는다."""
    rng = np.random.default_rng(seed)
    found = []
    for i in np.flatnonzero(pd.DatetimeIndex(index["sample_time"]).year == 2014)[::EVAL_STEP]:
        start, end, n = query_window(index, pd.Timestamp(index["sample_time"][i]), window)
        keep = used_channels(index, start, end)
        if keep.sum() < MIN_CHANNELS:
            continue
        pool = np.flatnonzero(index["end"][:n] >= window - 1)
        ends = index["end"][rng.choice(pool, CAP_DRAWS, replace=False)]
        found.append(dtw(index["z"][start : end + 1][:, keep], windows_at(index, ends, window, keep), band(window)))
    return float(np.quantile(np.concatenate(found), CAP_QUANTILE))


def evaluate_one(index, i, window, exclude_extreme):
    """질의 한 건의 검색 결과와 비교 대상. 최근·무작위도 유사 사례와 같은 시간 조건을 지킨다."""
    found = search(index, index["sample_id"][i], window, exclude_extreme)
    _, _, n = query_window(index, index["sample_id"][i], window)
    key = {"sample_id": index["sample_id"][i], "window": window, "exclude_extreme": exclude_extreme}
    excluded = ",".join(found["excluded"])
    cases = found["cases"].rename(
        columns={"start": "cand_start", "end": "cand_end", "sample_id": "cand_sample_id",
                 "sample_time": "cand_sample_time", "si": "cand_si"}
    )
    cases = cases.assign(query_start=found["start"], query_end=found["end"], excluded=excluded, **key)
    si = index["si"]
    sets = {
        "similar": cases["cand_si"].to_numpy(float),
        "recent": si[n - TOP_K : n],
        "random": si[np.random.default_rng([42, i]).choice(n, TOP_K, replace=False)],
    }
    row = key | {"sample_time": index["sample_time"][i], "si": si[i], "n_cases": len(cases),
                 "excluded": excluded, "note": found["note"]}
    for name, v in sets.items():
        row[name] = np.median(v) if len(v) else np.nan
        row[name + "_covers"] = bool(len(v) and v.min() <= si[i] <= v.max())
    return cases, row


def compare(q, train_median):
    """같은 시료에서 네 중앙값의 오차를 잰다. 차이는 유사 사례 - 비교 대상이고 음수면 유사 사례가 낫다."""
    q = q[q["n_cases"] > 0]
    methods = {"similar": q["similar"], "recent": q["recent"], "random": q["random"],
               "median": pd.Series(train_median, q.index)}
    error = {k: metrics.abs_error(q["si"], v) for k, v in methods.items()}
    day = q["sample_time"].dt.floor("D")
    week = (day - pd.Timestamp("2015-01-01")).dt.days // 7
    diff = {}
    for k in ("recent", "random", "median"):
        d = error["similar"] - error[k]
        diff[k] = {"day": metrics.block_bootstrap(d, day), "week": metrics.block_bootstrap(d, week)}
    covers = {k: float(q.loc[q["n_cases"] == TOP_K, k + "_covers"].mean()) for k in ("similar", "recent", "random")}
    return {"score": {k: metrics.score(q["si"], v) for k, v in methods.items()},
            "mae_diff": diff, "covers_actual_when_5": covers}


def violations(cases):
    """시간 조건을 어긴 사례 수와, 한 질의 안에서 서로 겹치는 사례 쌍 수."""
    late = (cases["cand_end"] >= cases["query_start"]) | (cases["cand_sample_time"] >= cases["query_start"])
    ordered = cases.sort_values("cand_start")
    g = ordered.groupby(["sample_id", "window", "exclude_extreme"])
    overlap = g["cand_start"].shift(-1) <= ordered["cand_end"]
    return {"late": int(late.sum()), "overlap": int(overlap.sum())}


def main():
    t0 = time.perf_counter()
    index = load_index()
    build_seconds = time.perf_counter() - t0
    when = pd.DatetimeIndex(index["sample_time"])
    train_median = float(np.median(index["si"][when.year <= 2014]))
    picked = np.flatnonzero(when.year >= 2015)[::EVAL_STEP]
    case = int(np.flatnonzero(index["sample_id"] == CASE)[0])
    todo = np.union1d(picked, [case])

    done = Parallel(n_jobs=4)(
        delayed(evaluate_one)(index, i, w, x) for i in todo for w in WINDOWS for x in (True, False)
    )
    cases = pd.concat([c for c, _ in done if len(c)], ignore_index=True)
    queries = pd.DataFrame([r for _, r in done])
    queries["in_eval"] = queries["sample_id"].isin(index["sample_id"][picked])
    first = ["sample_id", "window", "exclude_extreme", "rank", "query_start", "query_end"]
    cases = cases[first + [c for c in cases if c not in first]]
    cases.to_parquet(data.OUTPUTS / "4_neighbors.parquet", index=False)
    queries.to_parquet(data.OUTPUTS / "4_neighbors_queries.parquet", index=False)

    result, year = {}, queries["sample_time"].dt.year
    for w in WINDOWS:
        base = queries["in_eval"] & (queries["window"] == w)
        on, off = queries[base & queries["exclude_extreme"]], queries[base & ~queries["exclude_extreme"]]
        flagged = on["excluded"] != ""
        result[str(w)] = {
            "queries": len(on),
            "n_cases": {str(k): int(v) for k, v in on["n_cases"].value_counts().sort_index().items()},
            "with_excluded_channel": int(flagged.sum()),
            "2015-2016": compare(on, train_median),
            "2015": compare(on[year[on.index] == 2015], train_median),
            "2016": compare(on[year[on.index] == 2016], train_median),
            # 극단값 채널이 있던 질의에서만 두 선택지가 갈린다
            "flagged_only": {"exclude": compare(on[flagged], train_median),
                             "keep_n_cases": {str(k): int(v) for k, v in
                                              off.loc[flagged.to_numpy(), "n_cases"].value_counts().sort_index().items()}},
        }

    # 판정 규칙: 최근 5건과 학습 중앙값 모두에 대해 2015~16, 2015, 2016 의
    # 날짜·주 블록 95% 구간이 전부 0보다 아래인 창만 이점이 있다고 적는다.
    better = [
        w for w in WINDOWS
        if all(result[str(w)][p]["mae_diff"][k][b]["hi"] < 0
               for p in ("2015-2016", "2015", "2016") for k in ("recent", "median") for b in ("day", "week"))
    ]
    one = cases[cases["sample_id"] == CASE]
    summary = {
        "method": {
            "distance": "2013 평균·표준편차로 표준화, 채널·시각 제곱평균제곱근",
            "shortlist": SHORTLIST, "band_hours": {str(w): band(w) for w in WINDOWS},
            "extreme": f"창 안에 2013년 최솟값·최댓값을 2013 표준편차 {MARGIN}배 넘게 벗어난 행이 있는 채널",
            "min_channels": MIN_CHANNELS,
            "cap": {str(w): index["caps"][w] for w in WINDOWS},
            "cap_rule": "2014년 시료와 앞선 무작위 창의 DTW 거리 하위 5%",
            "cap_by_seed": {str(w): [distance_cap(index, w, s) for s in range(5)] for w in WINDOWS},
            "eval_sample": f"2015~16년 시료를 시각 순으로 {EVAL_STEP}건마다 1건, {len(picked)}건",
            "train_median": train_median,
            "mae_diff": "유사 사례 - 비교 대상(%p). 음수면 유사 사례가 낫다. 95% 구간, 날짜·7일 블록 재표집",
        },
        "violations": violations(cases),
        "cases": len(cases),
        "result": result,
        "windows_with_advantage": better,
        "use": "비교용 사례로만 쓴다. 추정값이나 확률로 쓰지 않는다",
        "example": {
            "sample_id": CASE,
            "queries": json.loads(queries[queries["sample_id"] == CASE].to_json(
                orient="records", date_format="iso", force_ascii=False)),
            "cases": json.loads(one.to_json(orient="records", date_format="iso", force_ascii=False)),
        },
    }
    (data.OUTPUTS / "4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")

    timing = {"build_index_seconds": build_seconds}
    for w in WINDOWS:
        spent = []
        for i in picked[:: len(picked) // 50]:
            t0 = time.perf_counter()
            search(index, index["sample_id"][i], w)
            spent.append((time.perf_counter() - t0) * 1000)
        timing[f"search_{w}h_ms"] = {"n": len(spent), "median": float(np.median(spent)), "max": max(spent)}
    (data.OUTPUTS / "4_timing.json").write_text(json.dumps(timing, indent=2), "utf-8")

    print("위반", summary["violations"], "사례", len(cases), "상한", summary["method"]["cap"])
    for w in WINDOWS:
        r = result[str(w)]
        print(f"[{w}시간] 질의 {r['queries']} 건수 {r['n_cases']} 제외 채널 있음 {r['with_excluded_channel']}")
        for p in ("2015-2016", "2015", "2016"):
            print(" ", p, {k: round(v["mae"], 4) for k, v in r[p]["score"].items()},
                  {k: [round(v["day"][x], 4) for x in ("mean", "lo", "hi")] for k, v in r[p]["mae_diff"].items()})
    print("이점이 있는 창", better or "없음")


if __name__ == "__main__":
    main()
