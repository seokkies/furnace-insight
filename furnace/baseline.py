"""기준 모델 재현. 실행: python -m furnace.baseline

outputs/0_predictions.parquet  시료별 실측과 추정(학습에 쓴 해의 추정은 빈 값)
outputs/0_excluded_si.csv      분석에서 뺀 Si 기록과 사유
outputs/0_summary.json         행 수, 해시, 지표 정의, 성적
"""
import json

import numpy as np
import pandas as pd

from furnace import data, metrics
from furnace.si_models import HGB_PARAMS, RIDGE_PENALTY, fit_hgb, fit_models, fit_ridge, hgb_inputs, ridge_inputs

MODELS = ["median", "hgb", "ridge27"]


def build_predictions(samples, process):
    """*_2013 열은 2013년만 학습해 2014~16년을, 나머지는 2013~14년을 학습해 2015~16년을 추정한 값."""
    out = samples.copy()
    for years, suffix in (((2013,), "_2013"), ((2013, 2014), "")):
        models = fit_models(samples, process, years)
        unseen = ~samples["sample_time"].dt.year.isin(years)
        for name in MODELS:
            out[name + suffix] = np.nan
            out.loc[unseen, name + suffix] = models[name](process, samples.loc[unseen, "process_cutoff"])
    return out


def rounding_noise(x, y, test, repeats=20):
    """입력에 상대 크기 1e-13 이하의 잡음을 넣고 부스팅을 다시 학습했을 때 성적의 범위.

    이동 평균의 마지막 자리 차이만으로 분기가 바뀌는 정도를 잰다.
    """
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(repeats):
        z = x * (1 + rng.uniform(-1e-13, 1e-13, x.shape))
        rows.append(metrics.score(y[test], fit_hgb(z[~test], y[~test])(z[test])))
    r = pd.DataFrame(rows)[["mae", "big_error"]]
    return {"repeats": repeats} | {
        k: {"min": float(r[k].min()), "median": float(r[k].median()), "max": float(r[k].max())} for k in r
    }


def main():
    process, si, table = data.load_process(), data.load("si"), data.load("model_table")
    labeled = data.label_si(si, process)
    samples = data.load_samples()
    pred = build_predictions(samples, process)
    pred.to_parquet(data.OUTPUTS / "0_predictions.parquet", index=False)
    labeled[labeled["exclusion"] != ""].to_csv(data.OUTPUTS / "0_excluded_si.csv", index=False, encoding="utf-8-sig")

    year = samples["sample_time"].dt.year.to_numpy()
    test, prior = year >= 2015, samples["prior_si_ok"].to_numpy()
    y = samples["si"].to_numpy()

    # 채널 하나를 뺀 모델
    x = hgb_inputs(process, samples["process_cutoff"])
    no_r = x[[c for c in x if c.split("_")[0] != "R"]]
    no_tp4 = ridge_inputs(process, samples["process_cutoff"], [c for c in data.CHANNELS if c != "Tp4"])
    hgb_no_r = fit_hgb(no_r[~test], y[~test])(no_r)
    ridge_no_tp4 = fit_ridge(no_tp4[~test & prior], y[~test & prior])(no_tp4)
    low_tp4 = (process["Tp4"].rolling(4).max() <= 1500).reindex(samples["process_cutoff"]).to_numpy()

    scores = {}

    def add(name, values, keep):
        periods = {"2014": year == 2014, "2015-2016": test, "2015": year == 2015, "2016": year == 2016}
        for period, rows in periods.items():
            k = rows & keep
            if k.any():
                scores[f"{name}.{period}"] = metrics.score(y[k], values[k])

    for m in MODELS:
        # 2014년 성적은 2013년만 학습한 모델, 2015~16년 성적은 2013~14년을 학습한 모델
        v = np.where(year == 2014, pred[m + "_2013"], pred[m])
        add(m, v, year > 2013)
        add(m + "_prior", v, prior)
        add(m + "_low_Tp4", v, low_tp4)
        add(m + "_high_si", v, y >= 0.8)
    add("ridge27_no_Tp4_prior", ridge_no_tp4, prior & test)
    add("hgb_no_R", hgb_no_r, test)

    gain = (metrics.abs_error(y, pred["median"]) - metrics.abs_error(y, pred["hgb"]))[test]
    month = samples["sample_time"].dt.strftime("%Y-%m").to_numpy()[test]
    monthly = pd.Series(gain).groupby(month).mean()

    checks = data.process_checks(process)
    columns = list(table.columns[5:])
    ours, theirs = x[columns].to_numpy(), table[columns].to_numpy()
    same = np.isclose(ours, theirs, rtol=0, atol=1e-9, equal_nan=True).all(axis=0)
    summary = {
        "source_sha256": data.source_hashes(),
        "rows": {
            "process": len(process),
            "process_start": str(process.index[0]),
            "process_end": str(process.index[-1]),
            "si": data.exclusion_counts(labeled),
            "samples_by_year": {str(k): int((year == k).sum()) for k in np.unique(year)},
            "process_checks": {k: int(v) for k, v in checks.sum().items()}
            | {
                "CO2 또는 H2 음수": int((checks["CO2 음수"] | checks["H2 음수"]).sum()),
                "합집합": int(checks.any(axis=1).sum()),
            },
        },
        "definitions": {
            "sample_id": "S + 시료 기록 시각(연월일시분)",
            "process_cutoff": "시료 기록 시각에서 1시간을 뺀 뒤 정시로 내림. 1시간은 가정",
            "big_error": "절대오차를 소수 10자리로 반올림한 값 > 0.20%p",
            "prior_si_ok": "2~6시간 전(양 끝 포함) 가장 최근 Si 기록이 양수",
            "median": "학습 시료의 Si 중앙값",
            "hgb": {"inputs": 230, "target": "log(Si)", "params": HGB_PARAMS, "train": "학습 구간 시료 전부"},
            "ridge27": {
                "inputs": 54,
                "target": "Si",
                "penalty": RIDGE_PENALTY,
                "train": "학습 구간 중 prior_si_ok. 추정은 조건을 못 채운 시료에도 낸다",
            },
            "scores": "모델[_부분집합].기간. 2014는 2013만 학습, 2015 이후는 2013~14 학습",
            "subsets": "prior=prior_si_ok, low_Tp4=입력 4시간에 Tp4 1,500°C 초과 없음, high_si=실측 0.8% 이상(사후 구분)",
        },
        "inputs_recomputed": {
            "columns": len(columns),
            "max_abs_diff": float(np.nanmax(np.abs(ours - theirs))),
            "blank_pattern_same": bool((np.isnan(ours) == np.isnan(theirs)).all()),
            "not_reproducible": [c for c, ok in zip(columns, same) if not ok],
        },
        "scores": scores,
        "hgb_gain_over_median": metrics.block_bootstrap(gain, month)
        | {"better_months": int((monthly > 0).sum()), "by_month": monthly.to_dict()},
        "hgb_rounding_noise": rounding_noise(x, y, test),
    }
    (data.OUTPUTS / "0_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")

    print(json.dumps(summary["rows"], ensure_ascii=False))
    print(json.dumps(summary["inputs_recomputed"], ensure_ascii=False))
    print(pd.DataFrame(scores).T.to_string())
    print("중앙값 대비 개선", {k: v for k, v in summary["hgb_gain_over_median"].items() if k != "by_month"})
    print("마지막 자리 잡음에 따른 범위", summary["hgb_rounding_noise"])


if __name__ == "__main__":
    main()
