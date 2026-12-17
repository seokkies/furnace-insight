"""Si 추정 모델: hgb(입력 230개), ridge27(입력 54개), median.

입력은 모두 공정 27열 시계열에서 다시 계산한다. 채널 값을 바꾼 시계열을 넣으면 같은 모델로
다시 추정할 수 있다.

    models = fit_models(samples, process, years=(2013,))
    models["hgb"](changed_process, samples["process_cutoff"])
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from furnace.data import CHANNELS, FLOW, TOP, WALL

HGB_PARAMS = dict(
    max_iter=100, learning_rate=0.055, max_leaf_nodes=9, min_samples_leaf=45, random_state=42, early_stopping=False
)
RIDGE_PENALTY = 10.0


def base_indicators(process):
    """시각별 지표 23개: 운전 변수 13개, 온도 요약 6개, 비율·차이 4개."""
    b = process[FLOW + ["R"]].copy()
    for name, cols in (("top", TOP), ("wall", WALL)):
        t = process[cols]
        b[f"med_{name}"] = t.median(axis=1)
        b[f"iqr_{name}"] = t.quantile(0.75, axis=1) - t.quantile(0.25, axis=1)
        b[f"span_{name}"] = t.max(axis=1) - t.min(axis=1)
    b["pressure_gap"] = b["Pc"] - b["Ph"]
    b["oxy_rate"] = b["Fo"] / b["Fb"].clip(lower=100)
    b["dp_frac"] = b["dPu"] / b["dP"].clip(lower=0.1)
    b["temp_gap"] = b["med_wall"] - b["med_top"]
    return b


def hgb_inputs(process, cutoffs):
    """지표 23개 × 시간 요약 10개 = 230열. 모델용 CSV의 입력 열과 이름·값이 같다.

    창은 cutoff 에서 끝나고, 기록 시작 직후처럼 창이 덜 찼으면 있는 값만 쓴다. data.process_checks 에 걸린
    시각도 창에서 빼지 않는다(CSV와 같은 방식). 표준편차는 표본 표준편차(ddof=1)다.
    """
    b = base_indicators(process)

    def avg(hours):
        return b.rolling(hours, min_periods=1).mean()

    a4 = avg(4)
    blocks = {
        "": b,
        "_avg4": a4,
        "_lag2": b.shift(2),
        "_lag6": b.shift(6),
        "_avg12": avg(12),
        "_avg24": avg(24),
        "_a4_m24": a4 - avg(24),
        "_a4_m168": a4 - avg(168),
        "_change4": a4 - a4.shift(4),
        "_std8": b.rolling(8, min_periods=2).std(),
    }
    x = pd.concat([v.add_suffix(k) for k, v in blocks.items()], axis=1)
    return x.loc[pd.DatetimeIndex(cutoffs)].reset_index(drop=True)


def ridge_inputs(process, cutoffs, channels=CHANNELS):
    """채널별 최근값과 4시간 평균."""
    p = process[list(channels)]
    x = pd.concat([p, p.rolling(4, min_periods=1).mean().add_suffix("_avg4")], axis=1)
    return x.loc[pd.DatetimeIndex(cutoffs)].reset_index(drop=True)


def fit_hgb(x, y):
    """학습 표본만 받는다. 중앙값 대체와 0.5~99.5백분위 제한도 이 표본에서 구한다."""
    median, lo, hi = x.median(), x.quantile(0.005), x.quantile(0.995)

    def prepare(z):
        return z[x.columns].fillna(median).clip(lo, hi, axis=1)

    model = HistGradientBoostingRegressor(**HGB_PARAMS).fit(prepare(x), np.log(y))
    return lambda z: np.exp(model.predict(prepare(z)))


def fit_ridge(x, y):
    """학습 표본의 평균·모집단 표준편차로 표준화하고 절편에는 벌점을 주지 않는다.

    빈 값은 학습 평균으로 둔다. 분석 대상 시료에는 빈 값이 없고, 채널을 지운 실험에서만 쓰인다.
    """
    mean, std, y_mean = x.mean(), x.std(ddof=0), float(np.mean(y))
    z = ((x - mean) / std).to_numpy()
    coef = np.linalg.solve(z.T @ z + RIDGE_PENALTY * np.eye(z.shape[1]), z.T @ (np.asarray(y) - y_mean))
    return lambda new: ((new[x.columns] - mean) / std).fillna(0).to_numpy() @ coef + y_mean


def fit_models(samples, process, years=(2013, 2014)):
    """years 에 든 시료로 학습한다. 값은 (공정 시계열, cutoff 목록)을 받아 Si(%)를 내는 함수다.

    hgb 와 median 은 그해 시료 전부, ridge27 은 그중 이전 Si 조건을 채운 시료로 학습한다.
    이전 Si 값 자체는 어느 모델에도 넣지 않는다.
    """
    s = samples[samples["sample_time"].dt.year.isin(years)]
    r = s[s["prior_si_ok"]]
    hgb = fit_hgb(hgb_inputs(process, s["process_cutoff"]), s["si"].to_numpy())
    ridge = fit_ridge(ridge_inputs(process, r["process_cutoff"]), r["si"].to_numpy())
    median = float(s["si"].median())
    return {
        "median": lambda p, cutoffs: np.full(len(cutoffs), median),
        "hgb": lambda p, cutoffs: hgb(hgb_inputs(p, cutoffs)),
        "ridge27": lambda p, cutoffs: ridge(ridge_inputs(p, cutoffs)),
    }
