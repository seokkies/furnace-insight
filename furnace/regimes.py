"""조업 상태: 운전 변수와 1시간 변화로 PCA + K-Means 군집을 만든다. 상태는 번호로만 부른다.

2013~14년으로 표준화, PCA, 군집 중심을 정하고 2015~16년에는 가까운 중심에 배정만 한다.
Si 와 온도 14개는 입력에 없다. 번호는 학습 시간이 많은 순서다.

군집 수는 2~8 가운데 7일 블록 재표집의 중앙값 ARI 가 0.8 이상인 가장 큰 수로 정한다.
0.8 이상이 하나도 없으면 ARI 가 가장 높은 수를 쓴다.

    python -m furnace.regimes        # 2_restored.parquet 이 먼저 있어야 한다
"""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

from furnace.data import FLOW, OUTPUTS, load_process, load_samples

OPERATING = FLOW + ["R"]
K_RANGE = range(2, 9)
ARI_MIN = 0.8
N_BOOT = 100
N_JOBS = 4


def features(process):
    """운전 변수 13개와 1시간 변화 13개. 그 시각이나 1시간 전에 송풍량이 0 이하거나 CO2·H2 가 음수면 빈 행이다."""
    x = process[OPERATING]
    ok = (x["Fb"] > 0) & (x["CO2"] >= 0) & (x["H2"] >= 0)
    f = pd.concat([x, x.diff().add_suffix("_d1")], axis=1)
    return f[ok & ok.shift(1, fill_value=False)].reindex(process.index)


def fit(x, k, seed=42):
    """학습 1~99백분위로 자르고 표준화한 뒤 분산 90%까지의 주성분에서 군집을 만든다."""
    lo, hi = x.quantile(0.01), x.quantile(0.99)
    c = x.clip(lo, hi, axis=1)
    mean, std = c.mean(), c.std(ddof=0)
    pca = PCA(0.9, svd_solver="full").fit(((c - mean) / std).to_numpy())
    model = {"lo": lo, "hi": hi, "mean": mean, "std": std, "pca": pca}
    with threadpool_limits(1):  # 여러 스레드로 더하면 순서에 따라 끝자리가 달라진다
        km = KMeans(k, n_init=10, random_state=seed).fit(project(model, x))
    order = np.argsort(-np.bincount(km.labels_, minlength=k), kind="stable")
    return model | {"centers": km.cluster_centers_[order]}


def project(model, x):
    return model["pca"].transform(((x.clip(model["lo"], model["hi"], axis=1) - model["mean"]) / model["std"]).to_numpy())


def assign(model, x):
    """가장 가까운 중심의 번호와 거리."""
    d = np.sqrt(((project(model, x)[:, None] - model["centers"][None]) ** 2).sum(2))
    return d.argmin(1), d.min(1)


def resample_ari(x, test, k, days, seed):
    """학습 날짜를 days 일 블록으로 복원 추출해 다시 학습하고, 같은 시각의 배정을 원래 군집과 비교한다."""
    base = fit(x, k)
    block = (x.index - x.index[0]).days // days
    rows = pd.Series(range(len(x))).groupby(np.asarray(block)).indices
    keys = np.array(list(rows))
    pick = np.random.default_rng(seed).choice(keys, len(keys))
    other = fit(x.iloc[np.concatenate([rows[b] for b in pick])], k, seed)
    return [adjusted_rand_score(assign(base, z)[0], assign(other, z)[0]) for z in (x, test)]


def reproducibility(x, test, ks, days):
    jobs = [(k, b) for k in ks for b in range(N_BOOT)]
    ari = Parallel(N_JOBS, inner_max_num_threads=1)(delayed(resample_ari)(x, test, k, days, b) for k, b in jobs)
    d = pd.DataFrame(ari, columns=["train", "test"]).assign(k=[k for k, _ in jobs])
    return {k: {f"{part}_{q}": float(g[part].quantile(v)) for part in ("train", "test")
                for q, v in (("p10", 0.1), ("median", 0.5), ("p90", 0.9))} for k, g in d.groupby("k")}


def choose_k(ari):
    stable = [k for k, v in ari.items() if v["train_median"] >= ARI_MIN]
    return max(stable) if stable else max(ari, key=lambda k: ari[k]["train_median"])


def transitions(state):
    """연속한 두 시각이 모두 배정된 경우만 센다. 빈 시각을 건너뛴 앞뒤는 전이가 아니다."""
    d = pd.DataFrame({"year": state.index.year, "from_state": state.shift(1), "to_state": state})
    d = d[state.notna() & state.shift(1).notna() & (state.index.to_series().diff() == pd.Timedelta("1h"))]
    n = d.astype(int).groupby(["year", "from_state", "to_state"]).size().rename("hours").reset_index()
    n["share"] = n["hours"] / n.groupby(["year", "from_state"])["hours"].transform("sum")
    return n


def stays(state):
    """같은 상태가 이어진 구간의 길이. 공백이나 기록 끝에 닿으면 실제 체류가 더 길 수 있어 cut 으로 표시한다."""
    gap = state.isna()
    run = ((state != state.shift(1)) & ~(gap & gap.shift(1, fill_value=False))).cumsum()
    edge = gap.shift(1, fill_value=True) | gap.shift(-1, fill_value=True)
    g = pd.DataFrame({"state": state, "edge": edge, "run": run})[~gap].groupby("run")
    return pd.DataFrame({"state": g["state"].first().astype(int), "hours": g.size(), "cut": g["edge"].any()})


def describe(values):
    return {"n": len(values), "mean": float(values.mean()), "std": float(values.std()),
            **{f"p{int(q * 100)}": float(values.quantile(q)) for q in (0.1, 0.5, 0.9)}}


def main():
    process, samples = load_process(), load_samples()
    x = features(process)
    used = x.dropna()
    train, test = used[used.index.year <= 2014], used[used.index.year >= 2015]

    ari = reproducibility(train, test, K_RANGE, 7)
    k = choose_k(ari)
    model = fit(train, k)
    number, distance = assign(model, used)
    table = pd.DataFrame({"state": pd.array([pd.NA] * len(process), "Int64"), "distance": np.nan}, index=process.index)
    table.loc[used.index, "state"], table.loc[used.index, "distance"] = number, distance
    far = np.quantile(distance[used.index.year <= 2014], 0.99)
    table["far"] = table["distance"] > far
    table["split"] = np.where(table.index.year <= 2014, "train", "test")
    table.reset_index().to_parquet(OUTPUTS / "2_regimes.parquet", index=False)
    state = table["state"].astype(float)
    moves = transitions(state)
    moves.to_csv(OUTPUTS / "2_transitions.csv", index=False, encoding="utf-8-sig")

    by_year = [fit(train[train.index.year == y], k) for y in (2013, 2014)]
    a, b = (pd.Series(assign(m, used)[0], used.index) for m in by_year)
    rng = np.random.default_rng(42).choice(len(train), 5000, replace=False)
    silhouette = {str(n): float(silhouette_score(project(m := fit(train, n), train)[rng], assign(m, train)[0][rng])) for n in K_RANGE}

    stay = stays(state)
    si_state = state.reindex(samples["process_cutoff"]).to_numpy()
    year = samples["sample_time"].dt.year
    restored = pd.read_parquet(OUTPUTS / "2_restored.parquet", columns=["time", "channel", "observed", "abnormal", "restored", "tolerance"])
    restored = restored[(restored["time"].dt.year >= 2015) & ~restored["abnormal"]].dropna(subset=["restored"])
    restored["ratio"] = (restored["observed"] - restored["restored"]).abs() / restored["tolerance"]
    restored["state"] = restored["time"].map(state)

    out = {
        "입력": {"변수": list(x.columns), "학습 시간": len(train), "평가 시간": len(test), "미배정 시간": int(x.isna().any(axis=1).sum()),
               "주성분 수": int(model["pca"].n_components_)},
        "군집 수별 재현성(7일 블록 100회)": {str(n): v for n, v in ari.items()},
        "군집 수별 실루엣(학습 5,000시각)": silhouette,
        "고른 군집 수": k,
        "고른 기준": f"중앙값 ARI {ARI_MIN} 이상 중 최대" if ari[k]["train_median"] >= ARI_MIN else "0.8 이상 없음, ARI 최고",
        "28일 블록 재현성": reproducibility(train, test, [k], 28)[k],
        "2013만 대 2014만 학습 ARI": {str(y): float(adjusted_rand_score(a[a.index.year == y], b[b.index.year == y])) for y in (2013, 2014, 2015, 2016)},
        "연도별 시간": {str(y): {str(int(s)): int(n) for s, n in g.value_counts().sort_index().items()} for y, g in state.groupby(state.index.year)},
        "학습 거리 99백분위 초과 비율": {str(y): float(g["far"].mean()) for y, g in table[table["state"].notna()].groupby(lambda t: t.year)},
        "상태별 중앙값": {str(s): {c: float(v) for c, v in g[OPERATING].median().items()} for s, g in train.groupby(assign(model, train)[0])},
        "상태별 체류": {str(s): {"구간": len(g), "공백에 닿은 구간": int(g["cut"].sum()), "시간 중앙값": float(g["hours"].median()), "시간 90백분위": float(g["hours"].quantile(0.9))} for s, g in stay.groupby("state")},
        "전이 중 같은 상태 유지 비율": {str(y): float(g.loc[g["from_state"] == g["to_state"], "hours"].sum() / g["hours"].sum()) for y, g in moves.groupby("year")},
        "상태별 Si(%)": {f"{y}/{int(s)}": describe(g) for (y, s), g in samples["si"].groupby([year, si_state])},
        "상태별 복원 오차/허용 폭 중앙값(2015~16 정상 칸, 채널 중앙값)": {
            f"{y}/{int(s)}": float(g.groupby("channel")["ratio"].median().median()) for (y, s), g in restored.groupby([restored["time"].dt.year, "state"])},
        "상태별 허용 폭 초과 비율(2015~16 정상 칸)": {
            f"{y}/{int(s)}": float((g["ratio"] > 1).mean()) for (y, s), g in restored.groupby([restored["time"].dt.year, "state"])},
    }
    (OUTPUTS / "2_regimes_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
