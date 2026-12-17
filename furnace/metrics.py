"""추정 오차 지표. 단위는 모두 %p."""
import numpy as np
import pandas as pd

BIG_ERROR = 0.20  # 현장 허용 오차가 아니라 비교용 임시 경계


def abs_error(actual, predicted):
    return np.abs(np.asarray(predicted, float) - np.asarray(actual, float))


def is_big_error(actual, predicted):
    """절대오차가 0.20을 넘으면 참. 0.68 - 0.48 이 부동소수점 때문에 0.20을 넘지 않도록
    소수 10자리로 반올림한 뒤 비교한다."""
    return abs_error(actual, predicted).round(10) > BIG_ERROR


def score(actual, predicted):
    e = abs_error(actual, predicted)
    if np.isnan(e).any():
        raise ValueError("실측이나 추정에 빈 값이 있다")
    return {
        "n": len(e),
        "mae": float(e.mean()),
        "p95": float(np.quantile(e, 0.95)),
        "big_error": int(is_big_error(actual, predicted).sum()),
        "negative": int((np.asarray(predicted) < 0).sum()),
    }


def block_bootstrap(values, blocks, n_boot=20000, seed=42):
    """블록(월 등)을 복원 추출해 시료 평균의 95% 구간을 낸다. 블록마다 합계와 건수를 함께 뽑는다."""
    g = pd.Series(np.asarray(values, float)).groupby(np.asarray(blocks)).agg(["sum", "count"])
    pick = np.random.default_rng(seed).integers(len(g), size=(n_boot, len(g)))
    means = g["sum"].to_numpy()[pick].sum(1) / g["count"].to_numpy()[pick].sum(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(np.mean(values)), "lo": float(lo), "hi": float(hi), "blocks": len(g)}
