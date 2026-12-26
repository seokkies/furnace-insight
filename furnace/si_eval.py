"""고정한 Si 추정 모델의 성적, 예측구간, 오류 민감도, 보류 규칙, 입력 조합. 실행: python -m furnace.si_eval

모델 구조와 학습 조건은 si_models.py 그대로다. 구간 폭, 보류 임계값, 입력 조합은 2013년만 학습한 모델의
2014년 추정으로 정하고, 2013~14년을 다시 학습한 모델의 2015~16년 추정에 고정해 적용한다.

outputs/3_scores.csv           모델 × 기간·월·실측 Si 구간별 성적
outputs/3_intervals.csv        예측구간의 포함률과 폭
outputs/3_sensitivity.csv      채널 × 오류 종류·강도 × 모델별 추정 변화
outputs/3_abstain.csv          보류 규칙 × 모델 × 기간. 같은 비율 무작위 보류와 비교
outputs/3_rule_inputs.parquet  시료별 추정과 보류 후보값. 실측은 넣지 않는다
outputs/3_subsets.csv          입력 조합별 오차
outputs/3_high_si_cases.csv    센서 이상 표시 없이 크게 놓친 고Si 시료
outputs/3_summary.json         위 표의 정의와 요약
"""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from furnace import data, metrics
from furnace.data import CHANNELS, TOP, WALL
from furnace.si_models import fit_hgb, fit_models, fit_ridge, hgb_inputs, ridge_inputs

MODELS = ["median", "hgb", "ridge27"]
JOBS = 4
SEED = 42
HIGH_SI = 0.8
HOT = 1500.0
WINDOW = 168  # hgb 입력 가운데 가장 긴 창(시간)
LEVELS = {80: (0.10, 0.90), 90: (0.05, 0.95)}
SI_BANDS = [0, 0.3, 0.4, 0.5, 0.6, HIGH_SI, np.inf]

# 보류 비율 상한. 현장의 검토 가능량을 몰라 둔 가정이고 10%를 기본으로 쓴다. 임계값은 추정과 입력만 보고 정한다.
HOLD_CAPS = [0.05, 0.10, 0.20]
MAIN_CAP = 0.10
RULES = ["추정 음수", "모델 차이", "범위 밖 입력 수", "1,500°C 초과", "음수 또는 모델 차이"]
# 보정 묶음은 규칙 5개 × 모델 2개(hgb, ridge27)의 2015~16년 잔여 MAE, 10개다. 판정에는 보정한 구간을 쓴다.
N_TESTS = len(RULES) * 2

GROUPS = {
    "송풍": ["Fb", "Ph", "Pc", "Fo", "Th", "Tc"],
    "압력차": ["dP", "dPu", "dPl", "Pt"],
    "가스": ["CO2", "H2"],
    "노정 온도": TOP,
    "노벽 온도": WALL,
    "광석·코크스 비율": ["R"],
}


def month_of(t):
    return t.dt.strftime("%Y-%m").to_numpy()


def period_masks(sample_time):
    year = sample_time.dt.year.to_numpy()
    return {"2014": year == 2014, "2015-2016": year >= 2015, "2015": year == 2015, "2016": year == 2016}


# ---------------------------------------------------------------- 추정과 성적
def predict_all(samples, process):
    """2014년은 2013년 학습 모델, 2015~16년은 2013~14년 학습 모델의 추정. *_2013 은 앞 모델을 끝까지 쓴 값."""
    old, new = fit_models(samples, process, (2013,)), fit_models(samples, process, (2013, 2014))
    year = samples["sample_time"].dt.year
    out = samples[year > 2013].reset_index(drop=True)
    late = out["sample_time"].dt.year.to_numpy() >= 2015
    for m in MODELS:
        out[m + "_2013"] = old[m](process, out["process_cutoff"])
        out[m] = np.where(late, new[m](process, out["process_cutoff"]), out[m + "_2013"])
    return out, new


def score_table(pred):
    """중앙값 대비 개선의 구간은 기간·Si 구간은 월 블록, 월별 성적은 날짜 블록으로 다시 뽑았다."""
    month, day = month_of(pred["sample_time"]), pred["sample_time"].dt.strftime("%Y-%m-%d").to_numpy()
    y = pred["si"].to_numpy()
    edges = [f"{a:g} 이상" + ("" if np.isinf(b) else f" {b:g} 미만") for a, b in zip(SI_BANDS, SI_BANDS[1:])]
    band = np.array(edges)[np.digitize(y, SI_BANDS) - 1]
    periods = period_masks(pred["sample_time"])
    parts = [("기간", p, k, month) for p, k in periods.items()]
    parts += [("월", v, month == v, day) for v in np.unique(month)]
    parts += [(f"실측 Si 구간 {p}", v, k & (band == v), month) for p, k in periods.items() for v in edges]
    rows = []
    for m in MODELS:
        gain = metrics.abs_error(y, pred["median"]) - metrics.abs_error(y, pred[m])
        for part, name, keep, blocks in parts:
            if not keep.any():
                continue
            v = pred.loc[keep, m].to_numpy()
            b = metrics.block_bootstrap(gain[keep], blocks[keep])
            rows.append(
                {"model": m, "part": part, "name": name}
                | metrics.score(y[keep], v)
                | {"bias": float((v - y[keep]).mean())}
                | {"gain_vs_median": b["mean"], "gain_lo": b["lo"], "gain_hi": b["hi"], "blocks": b["blocks"]}
            )
    return pd.DataFrame(rows)


def jitter_predictions(samples, process, repeats=20):
    """입력에 상대 크기 1e-13 이하의 잡음을 넣고 다시 학습한 hgb 의 2015~16년 추정(반복 × 시료)."""
    x, y = hgb_inputs(process, samples["process_cutoff"]), samples["si"].to_numpy()
    test = samples["sample_time"].dt.year.to_numpy() >= 2015
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(repeats):
        z = x * (1 + rng.uniform(-1e-13, 1e-13, x.shape))
        out.append(fit_hgb(z[~test], y[~test])(z[test]))
    return np.array(out)


# ---------------------------------------------------------------- 예측구간
def interval_table(pred):
    """구간 = 추정 + 2014년 잔차(실측 - 추정) 분위수. 잔차는 2013년만 학습한 모델의 것이다."""
    month, y = month_of(pred["sample_time"]), pred["si"]
    periods = period_masks(pred["sample_time"])
    first = periods.pop("2014")
    periods["2015-2016 고Si"] = periods["2015-2016"] & (y >= HIGH_SI).to_numpy()
    rows = []
    for m in MODELS:
        residual = (y - pred[m])[first]
        for level, q in LEVELS.items():
            lo, hi = residual.quantile(q[0]), residual.quantile(q[1])
            for fit, col in (("2013~14 재학습", m), ("2013 그대로", m + "_2013")):
                inside = ((y >= pred[col] + lo) & (y <= pred[col] + hi)).to_numpy()
                for period, keep in periods.items():
                    b = metrics.block_bootstrap(inside[keep], month[keep])
                    by_month = pd.Series(inside[keep]).groupby(month[keep]).mean()
                    rows.append(
                        {"model": m, "level": level, "fit": fit, "period": period, "n": int(keep.sum())}
                        | {"add_lo": lo, "add_hi": hi, "width": hi - lo, "coverage": b["mean"]}
                        | {"coverage_lo": b["lo"], "coverage_hi": b["hi"]}
                        | {"month_min": by_month.min(), "month_max": by_month.max()}
                    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 오류 주입
def flagged_within(process, cutoffs, hours):
    """cutoff 에서 끝나는 hours 시간 안에 data.process_checks 에 걸렸거나 온도 채널이 1,500°C 를 넘은 시각이 있는지."""
    bad = data.process_checks(process).any(axis=1) | (process[TOP + WALL] > HOT).any(axis=1)
    return bad.astype(float).rolling(hours, min_periods=1).max().reindex(cutoffs).to_numpy() == 1


def stack_windows(process, cutoffs):
    """시료마다 cutoff 에서 끝나는 168행을 떼어 이어 붙인다. 시각은 가짜이고 창의 끝에서만 추정한다.

    시료별로 따로 오류를 넣기 위한 것이다. 이어 붙인 앞 시료의 값은 168시간 창 밖이라 추정에 들어가지 않는다.
    """
    end = process.index.get_indexer(pd.DatetimeIndex(cutoffs))
    if (end < WINDOW - 1).any():
        raise ValueError("직전 168시간이 다 없는 시료가 있다")
    rows = (end[:, None] + np.arange(-WINDOW + 1, 1)).ravel()
    stacked = process.iloc[rows].set_axis(pd.date_range("2100-01-01", periods=len(rows), freq="h"))
    return stacked, stacked.index[WINDOW - 1 :: WINDOW]


def scenarios(channel):
    """(종류, 강도, 지속 시간). 강도 단위는 학습 기간의 IQR/1.349, 온도 극단값만 °C."""
    out = [("편향", k, 24) for k in (-10, -3, -1, 1, 3, 10)] + [("급등", k, 1) for k in (3, 10)]
    out += [("고정", 0, 6), ("고정", 0, 24), ("결측", 0, 4), ("결측", 0, 24)]
    return out + ([("온도 극단값", 2000, 24)] if channel in TOP + WALL else [])


def inject(stacked, channel, kind, strength, hours, unit):
    """창 끝 hours 행의 채널 값을 바꾼 사본. 물리적으로 가능한 값인지는 따지지 않는다."""
    v = stacked[channel].to_numpy(dtype=float).reshape(-1, WINDOW).copy()
    if kind in ("편향", "급등"):
        v[:, -hours:] += strength * unit
    elif kind == "고정":
        v[:, -hours:] = v[:, -hours - 1][:, None]
    elif kind == "결측":
        v[:, -hours:] = np.nan
    elif kind == "온도 극단값":
        v[:, -hours:] = strength
    else:
        raise ValueError(kind)
    return stacked.assign(**{channel: v.ravel()})


def sensitivity_sample(pred, process):
    """2015~16년 시료 중 직전 168시간에 센서 이상(송풍량 0 이하, CO2·H2 음수, 온도 3311.20 이나 1,500°C 초과)이 없는 것만 시간순으로 세워
    첫 건부터 10번째마다 하나."""
    late = pred[pred["sample_time"].dt.year >= 2015]
    return late[~flagged_within(process, late["process_cutoff"], WINDOW)].iloc[::10].reset_index(drop=True)


def sensitivity_table(chosen, process, models):
    stacked, ends = stack_windows(process, chosen["process_cutoff"])
    past = process[process.index.year <= 2014]
    unit = (past.quantile(0.75) - past.quantile(0.25)) / 1.349
    y, month = chosen["si"].to_numpy(), month_of(chosen["sample_time"])
    names = ["hgb", "ridge27"]
    base = {m: models[m](stacked, ends) for m in names}

    def run(channel, kind, strength, hours):
        changed = inject(stacked, channel, kind, strength, hours, unit[channel])
        rows = []
        for m in names:
            new = models[m](changed, ends)
            move = np.abs(new - base[m])
            before, after = metrics.score(y, base[m]), metrics.score(y, new)
            b = metrics.block_bootstrap(metrics.abs_error(y, new) - metrics.abs_error(y, base[m]), month, n_boot=2000)
            rows.append(
                {"channel": channel, "kind": kind, "strength": strength, "hours": hours, "model": m}
                | {"mean_move": move.mean(), "p95_move": np.quantile(move, 0.95), "max_move": move.max()}
                | {"mae_before": before["mae"], "mae_after": after["mae"]}
                | {"mae_change": b["mean"], "change_lo": b["lo"], "change_hi": b["hi"]}
                | {"big_before": before["big_error"], "big_after": after["big_error"], "negative_after": after["negative"]}
            )
        return rows

    jobs = [(c, *s) for c in CHANNELS for s in scenarios(c)]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=JOBS)(delayed(run)(*j) for j in jobs)
    drift = {m: float(np.abs(base[m] - chosen[m].to_numpy()).max()) for m in names}
    return pd.DataFrame([r for part in rows for r in part]), drift


def sensitivity_by_kind(sens):
    """오류 종류·강도별로 채널 27개(온도 극단값은 14개)를 모은 값과 오차가 가장 크게 늘어난 채널."""
    g = sens.groupby(["kind", "strength", "hours", "model"], sort=False)
    out = g.agg(
        mean_move=("mean_move", "mean"),
        worst_mean_move=("mean_move", "max"),
        mae_change=("mae_change", "mean"),
        worst_mae_change=("mae_change", "max"),
        negative_after=("negative_after", "sum"),
    )
    out["worst_channel"] = sens.loc[g["mae_change"].idxmax(), "channel"].to_numpy()
    return out.reset_index()


# ---------------------------------------------------------------- 보류 규칙
def out_of_range(process, cutoffs, train_cutoffs):
    """채널별로 최근값이나 4시간 평균이 학습 시료의 0.5~99.5백분위를 벗어났는지. 채널 수를 센다."""
    x, ref = ridge_inputs(process, cutoffs), ridge_inputs(process, train_cutoffs)
    out = (x < ref.quantile(0.005)) | (x > ref.quantile(0.995))
    return pd.DataFrame({c: out[c] | out[c + "_avg4"] for c in CHANNELS})


def names_where(flags):
    cols = np.array(flags.columns)
    return [",".join(cols[row]) for row in flags.to_numpy(dtype=bool)]


def rule_inputs(pred, samples, process):
    """보류 판단에 쓰는 시료별 값. 실측을 담지 않는다."""
    year, late = samples["sample_time"].dt.year, pred["sample_time"].dt.year.to_numpy() >= 2015
    out = pred[["sample_id", "sample_time", "process_cutoff"]].copy()
    out["train_years"] = np.where(late, "2013-2014", "2013")
    for m in MODELS:
        out[m] = pred[m]
    out["model_gap"] = (pred["hgb"] - pred["ridge27"]).abs()
    flags = out_of_range(process, pred["process_cutoff"], samples.loc[year <= 2014, "process_cutoff"])
    flags[~late] = out_of_range(process, pred["process_cutoff"], samples.loc[year == 2013, "process_cutoff"])[~late]
    out["n_out_of_range"] = flags.sum(axis=1).astype(int)
    out["out_of_range_channels"] = names_where(flags)
    hot = (process[TOP + WALL] > HOT).astype(float).rolling(4, min_periods=4).max()
    hot = hot.reindex(pred["process_cutoff"]).eq(1).reset_index(drop=True)
    out["n_hot"] = hot.sum(axis=1).astype(int)
    out["hot_channels"] = names_where(hot)
    return out


def thresholds(rule_2014, cap):
    """2014년 보류 비율이 상한을 넘지 않는 가장 낮은 임계값. 실측은 보지 않는다."""
    n = rule_2014["n_out_of_range"]
    k = next(k for k in range(1, len(CHANNELS) + 2) if (n >= k).mean() <= cap)
    return {"model_gap": float(rule_2014["model_gap"].quantile(1 - cap)), "n_out_of_range": int(k)}


def holds(r, model, t):
    negative, gap = r[model] < 0, ~(r["model_gap"] <= t["model_gap"])  # 추정이 비면 차이도 비어 기준 안인지 알 수 없다
    flags = [negative, gap, r["n_out_of_range"] >= t["n_out_of_range"], r["n_hot"] > 0, negative | gap]
    return dict(zip(RULES, flags))


def compare_with_random(e, big, hold, month, repeats=2000):
    """규칙으로 뺀 뒤의 성적을 같은 수를 무작위로 뺀 분포와 견준다.

    무작위 보류의 기대값은 전체 평균과 같다. 걸린 시료가 며칠에 몰리는 데서 오는 흔들림은 무작위 분포에
    나타나지 않으므로 (잔여 - 전체)의 월 블록 구간을 함께 낸다.
    """
    n, keep = len(e), ~hold
    out = {"n": n, "held": int(hold.sum()), "held_rate": hold.mean(), "mae_all": e.mean()}
    out |= {"big_all": int(big.sum()), "big_rate_all": big.mean(), "big_caught": int(big[hold].sum())}
    out["big_excess"] = out["big_caught"] - big.mean() * hold.sum()  # 같은 수를 무작위로 뺄 때보다 더 잡은 큰 오류
    if not hold.any() or hold.all():
        return out
    out |= {"mae_held": e[hold].mean(), "mae_rest": e[keep].mean(), "big_rest": int(big[keep].sum())}
    out["big_rate_rest"] = big[keep].mean()
    rng = np.random.default_rng(SEED)
    picks = np.array([rng.permutation(n)[: keep.sum()] for _ in range(repeats)])
    for name, v in (("mae", e), ("big_rate", big)):
        lo, hi = np.quantile(v[picks].mean(axis=1), [0.025, 0.975])
        out |= {f"random_{name}_lo": lo, f"random_{name}_hi": hi}

    g = pd.DataFrame({"n": 1.0, "n_rest": keep * 1.0, "mae": e, "mae_rest": e * keep})
    g = g.assign(big_rate=big * 1.0, big_rate_rest=big * keep * 1.0).groupby(month).sum()
    pick = np.random.default_rng(SEED).integers(len(g), size=(20000, len(g)))
    s = {c: g[c].to_numpy()[pick].sum(axis=1) for c in g}
    ok = s["n_rest"] > 0
    tail = 0.05 / N_TESTS / 2
    for name in ("mae", "big_rate"):
        d = s[name + "_rest"][ok] / s["n_rest"][ok] - s[name][ok] / s["n"][ok]
        q = np.quantile(d, [0.025, 0.975, tail, 1 - tail])
        out[name + "_change"] = out[name + "_rest"] - out[name + "_all"]
        out |= {f"{name}_change_{k}": v for k, v in zip(("lo", "hi", "adj_lo", "adj_hi"), q)}
    by_month = pd.Series(month[hold]).value_counts()
    out |= {"held_months": len(by_month), "top_month": by_month.index[0], "top_month_share": by_month.iloc[0] / hold.sum()}
    return out


def verdict(total, years):
    """2015~16년 전체와 연도별 결과로 이점 유무를 적는다."""
    if not total["held"]:
        return "걸린 시료 없음"
    if not (total["mae_rest"] < total["random_mae_lo"] and total["big_rate_rest"] < total["random_big_rate_lo"]):
        return "이점 없음"
    if all(r["held"] and r["mae_change"] < 0 for r in years) and total["mae_change_adj_hi"] < 0:
        return "이점 있음"
    return "무작위보다 낮지만 일관되지 않음"


def jitter_effect(y, rules, jitter, rule, t):
    """hgb 를 잡음만 바꿔 다시 학습했을 때 보류 전후 큰 오류의 범위."""
    rows = []
    for p in jitter:
        hold = holds(rules.assign(hgb=p, model_gap=np.abs(p - rules["ridge27"])), "hgb", t)[rule].to_numpy()
        big = metrics.is_big_error(y, p)
        rows.append((big.sum(), big[~hold].sum(), big[~hold].mean() - big.mean()))
    lo, hi = np.min(rows, axis=0), np.max(rows, axis=0)
    names = ("big_all", "big_rest", "big_rate_change")
    return {f"jitter_{k}_min": v for k, v in zip(names, lo)} | {f"jitter_{k}_max": v for k, v in zip(names, hi)}


def abstain_table(pred, rules, jitter):
    month, y = month_of(pred["sample_time"]), pred["si"].to_numpy()
    periods = period_masks(pred["sample_time"])
    late = periods["2015-2016"]
    chosen = {cap: thresholds(rules[periods["2014"]], cap) for cap in HOLD_CAPS}
    rows = []
    for cap, t in chosen.items():
        cut = {"모델 차이": t["model_gap"], "음수 또는 모델 차이": t["model_gap"], "범위 밖 입력 수": t["n_out_of_range"]}
        for m in ("hgb", "ridge27"):
            e, big = metrics.abs_error(y, pred[m]), metrics.is_big_error(y, pred[m])
            for rule, hold in holds(rules, m, t).items():
                if cap != MAIN_CAP and rule not in cut:
                    continue  # 임계값이 없는 규칙은 상한과 무관하다
                hold = hold.to_numpy()
                part = {
                    p: {"model": m, "rule": rule, "cap_2014": cap, "threshold": cut.get(rule, np.nan), "period": p}
                    | compare_with_random(e[k], big[k], hold[k], month[k])
                    for p, k in periods.items()
                }
                if cap == MAIN_CAP:
                    part["2015-2016"]["verdict"] = verdict(part["2015-2016"], [part["2015"], part["2016"]])
                    part["2015-2016"] |= {f"big_excess_{p}": part[p]["big_excess"] for p in ("2015", "2016")}
                    if m == "hgb":
                        part["2015-2016"] |= jitter_effect(y[late], rules[late], jitter, rule, t)
                rows += part.values()
    return pd.DataFrame(rows), chosen


# ---------------------------------------------------------------- 입력 조합
def fit_predict(model, process, samples, channels, train, target):
    """channels 만으로 만든 입력으로 학습하고 target 시료를 추정한다.

    hgb 의 온도 요약은 남은 채널만으로 내고, 뺀 채널이 들어가는 비율·차이 지표는 함께 뺀다.
    """
    cut, y = samples["process_cutoff"], samples["si"].to_numpy()
    if model == "ridge27":
        x = ridge_inputs(process, cut, channels)
        train = train & samples["prior_si_ok"].to_numpy()
        return fit_ridge(x[train], y[train])(x[target])
    gone = {c: np.nan for c in CHANNELS if c not in channels}
    x = hgb_inputs(process.assign(**gone), cut).dropna(axis=1, how="all")
    return fit_hgb(x[train], y[train])(x[target])


def backward_path(start, mae):
    """한 채널씩 빼며 mae(조합 목록)가 가장 낮은 조합으로 내려간다. 채널이 하나 남을 때까지."""
    path = [tuple(start)]
    while len(path[-1]) > 1:
        options = [tuple(c for c in path[-1] if c != drop) for drop in path[-1]]
        path.append(options[int(np.argmin(mae(options)))])
    return path


def subset_table(samples, process):
    """2013 학습 → 2014년 MAE 로 조합을 고르고, 2013~14 학습 → 2015~16년에서 고정 평가한다."""
    year, y = samples["sample_time"].dt.year.to_numpy(), samples["si"].to_numpy()
    valid, test = year == 2014, year >= 2015
    month = month_of(samples["sample_time"])[test]
    odd = samples.loc[valid, "sample_time"].dt.month.to_numpy() % 2 == 1
    halves = {"2014 전체": odd | ~odd, "2014 홀수 달": odd, "2014 짝수 달": ~odd}
    everything = tuple(CHANNELS)
    bundles = [
        tuple(c for c in CHANNELS if any(c in GROUPS[g] for g in combo))
        for k in range(1, len(GROUPS) + 1)
        for combo in combinations(GROUPS, k)
    ]
    rows, stability = [], {}
    with parallel_config(backend="loky", inner_max_num_threads=1), Parallel(n_jobs=JOBS) as pool:

        def errors(model, sets, train, target):
            got = pool(delayed(fit_predict)(model, process, samples, s, train, target) for s in sets)
            return dict(zip(sets, (metrics.abs_error(y[target], p) for p in got)))

        for m in ("hgb", "ridge27"):
            known = {}

            def mae(sets, keep=halves["2014 전체"]):
                new = [s for s in sets if s not in known]
                known.update(errors(m, new, year == 2013, valid))
                return [known[s][keep].mean() for s in sets]

            def best(sets, keep=halves["2014 전체"]):
                return sets[int(np.argmin(mae(sets, keep)))]

            paths = {h: backward_path(CHANNELS, lambda sets, k=k: mae(sets, k)) for h, k in halves.items()}
            ends = {h: best(paths[h], k) for h, k in halves.items()}
            a, b = set(ends["2014 홀수 달"]), set(ends["2014 짝수 달"])
            stability[m] = {h: list(s) for h, s in ends.items()} | {"홀짝 달 교집합/합집합": len(a & b) / len(a | b)}

            path = paths["2014 전체"]
            fewest = min((s for s in path if mae([s]) <= mae([everything])), key=len)
            picked = {("채널 순차", best(path)): ["2014 최소 오차"], ("묶음 전수", best(bundles)): ["2014 최소 오차"]}
            picked.setdefault(("채널 순차", fewest), []).append("2014년에 27열보다 나쁘지 않은 최소 개수")
            table = [("채널 순차", s) for s in path] + [("묶음 전수", s) for s in bundles]
            table += [("정해 둔 비교", tuple(c for c in CHANNELS if c != drop)) for drop in ("R", "Tp4")]
            mae([s for _, s in table])
            later = errors(m, list(dict.fromkeys(s for _, s in table)), year <= 2014, test)
            for how, s in table:
                e = later[s]
                d = e - later[everything]
                boot = metrics.block_bootstrap(d, month, n_boot=5000)
                monthly, y15 = pd.Series(d).groupby(month).mean(), year[test] == 2015
                rows.append(
                    {"model": m, "search": how, "n_channels": len(s), "channels": ",".join(s)}
                    | {"dropped": ",".join(c for c in CHANNELS if c not in s), "picked": "; ".join(picked.get((how, s), []))}
                    | {"mae_2014": mae([s])[0], "mae": e.mean(), "p95": np.quantile(e, 0.95)}
                    | {"big_error": int((e.round(10) > metrics.BIG_ERROR).sum())}
                    | {"worst_month_mae": pd.Series(e).groupby(month).mean().max()}
                    | {"mae_2015": e[y15].mean(), "mae_2016": e[~y15].mean()}
                    | {"diff": boot["mean"], "diff_lo": boot["lo"], "diff_hi": boot["hi"]}
                    | {"diff_2015": d[y15].mean(), "diff_2016": d[~y15].mean()}
                    | {"better_months": int((monthly < 0).sum()), "months": len(monthly)}
                )
    t = pd.DataFrame(rows)
    t["consistent_gain"] = (t["diff_hi"] < 0) & (t["diff_2015"] < 0) & (t["diff_2016"] < 0)
    return t, stability


# ---------------------------------------------------------------- 고Si 사례
def high_si_cases(pred, rules, process, samples):
    """직전 168시간에 센서 이상 표시가 없는데 hgb 가 크게 놓친 고Si 시료. 24시간 안에 이어진 고Si 는 한 사건으로
    묶어 오차가 가장 큰 시료 하나만 남기고, 오차가 큰 사건부터 5건까지 낸다."""
    t = samples["sample_time"]
    near = samples[["sample_id"]].assign(
        previous_si=samples["si"].shift(),
        hours_from_previous=(t - t.shift()).dt.total_seconds() / 3600,
        next_si=samples["si"].shift(-1),
        hours_to_next=(t.shift(-1) - t).dt.total_seconds() / 3600,
    )
    d = pred.merge(near, on="sample_id", validate="1:1")
    d = d.merge(rules[["sample_id", "n_out_of_range", "out_of_range_channels"]], on="sample_id", validate="1:1")
    d["abs_error"] = metrics.abs_error(d["si"], d["hgb"])
    d["big"] = metrics.is_big_error(d["si"], d["hgb"])
    d["flagged"] = flagged_within(process, d["process_cutoff"], WINDOW)
    for h in (24, WINDOW):
        d[f"blast_min_{h}h"] = process["Fb"].rolling(h).min().reindex(d["process_cutoff"]).to_numpy()
    high = d[(d["sample_time"].dt.year >= 2015) & (d["si"] >= HIGH_SI)].copy()
    high["event"] = (high["sample_time"].diff() > pd.Timedelta("24h")).cumsum() + 1
    high["event_samples"] = high.groupby("event")["event"].transform("size")
    ok = high[~high["flagged"] & high["big"]].sort_values("abs_error", ascending=False, kind="stable")
    cases = ok.drop_duplicates("event").head(5)
    counts = {
        "고Si": len(high),
        "고Si 사건": int(high["event"].nunique()),
        "고Si 중 큰 오류": int(high["big"].sum()),
        "이상 표시 없는 큰 오류": len(ok),
        "이상 표시 없는 큰 오류의 사건": int(ok["event"].nunique()),
        "고Si 절대오차 중앙값": float(high["abs_error"].median()),
        "뽑은 사례의 절대오차 중앙값": float(cases["abs_error"].median()) if len(cases) else None,
    }
    cols = ["sample_id", "sample_time", "process_cutoff", "si", "hgb", "ridge27", "abs_error"]
    cols += ["previous_si", "hours_from_previous", "next_si", "hours_to_next", "event", "event_samples"]
    cols += ["n_out_of_range", "out_of_range_channels", "blast_min_24h", "blast_min_168h"]
    return cases[cols], counts


def reference_sample(pred, rules, process, samples, t):
    """2016-03-01 00:10 시료의 추정과 보류 사유. Tp4를 뺀 릿지 추정도 함께 낸다."""
    key = "S201603010010"
    train = samples["sample_time"].dt.year.to_numpy() <= 2014
    no_tp4 = [c for c in CHANNELS if c != "Tp4"]
    i = pred.index[pred["sample_id"] == key][0]
    now = pred.loc[i, ["si", "ridge27", "hgb"]].to_dict()
    now["ridge27_no_Tp4"] = fit_predict("ridge27", process, samples, no_tp4, train, (samples["sample_id"] == key).to_numpy())[0]
    return {
        "sample_id": key,
        "values": {k: float(v) for k, v in now.items()},
        "held_by": {m: [k for k, v in holds(rules.loc[[i]], m, t).items() if v.iloc[0]] for m in ("hgb", "ridge27")},
        "hot_channels": rules["hot_channels"][i],
    }


def records(df):
    return json.loads(df.to_json(orient="records", force_ascii=False, double_precision=10, date_format="iso"))


def save(df, name):
    df.to_csv(data.OUTPUTS / name, index=False, encoding="utf-8-sig")


def main():
    process, samples = data.load_process(), data.load_samples()
    pred, models = predict_all(samples, process)
    scores, intervals = score_table(pred), interval_table(pred)
    save(scores, "3_scores.csv")
    save(intervals, "3_intervals.csv")

    tested = sensitivity_sample(pred, process)
    sens, drift = sensitivity_table(tested, process, models)
    save(sens, "3_sensitivity.csv")

    rules = rule_inputs(pred, samples, process)
    abstain, chosen = abstain_table(pred, rules, jitter_predictions(samples, process))
    save(abstain, "3_abstain.csv")
    rules.to_parquet(data.OUTPUTS / "3_rule_inputs.parquet", index=False)

    cases, case_counts = high_si_cases(pred, rules, process, samples)
    save(cases, "3_high_si_cases.csv")
    subsets, stability = subset_table(samples, process)
    save(subsets, "3_subsets.csv")

    main_rules = abstain[(abstain["cap_2014"] == MAIN_CAP) & (abstain["period"] == "2015-2016")]
    shown = (subsets["picked"] != "") | (subsets["search"] == "정해 둔 비교") | (subsets["n_channels"] == len(CHANNELS))
    summary = {
        "definitions": {
            "fit": "2014년 추정은 2013년 학습, 2015~16년 추정은 2013~14년 학습. 2014년에 정한 값은 재학습한 모델에 그대로 옮겼다",
            "bias": "추정 - 실측의 평균",
            "si_band": "실측으로 나눈 사후 구분. 가운데로 몰린 추정은 낮은 구간에서 양, 높은 구간에서 음의 편향을 보인다",
            "interval": interval_table.__doc__,
            "sensitivity_sample": sensitivity_sample.__doc__,
            "sensitivity_unit": "2013~14년 공정 시각의 IQR/1.349. 온도 극단값은 채널을 2,000°C 로 둔다",
            "n_out_of_range": out_of_range.__doc__,
            "n_hot": "입력 4시간에 1,500°C 를 넘은 온도 채널 수. 두 모델 모두 27열을 다 쓴다",
            "thresholds": thresholds.__doc__,
            "hold_cap": "보류 비율 상한 10%는 가정이다. 5%와 20%는 3_abstain.csv 에 있다",
            "verdict": "잔여 MAE와 큰 오류 비율이 모두 무작위 95% 범위 아래이고, 두 해 모두 MAE가 줄고, "
            f"비교 {N_TESTS}개로 보정한 월 블록 구간의 상한이 0 미만이면 이점 있음",
            "subset_choice": subset_table.__doc__,
            "consistent_gain": "27열 대비 MAE 차이의 월 블록 95% 상한이 0 미만이고 2015년과 2016년 모두 감소. 보정하지 않았다",
            "high_si_cases": high_si_cases.__doc__,
        },
        "scores": records(scores[scores["part"] != "월"]),
        "intervals": records(intervals),
        "sensitivity": {"samples": len(tested), "stack_max_diff": drift, "by_kind": records(sensitivity_by_kind(sens))},
        "abstain": {
            "thresholds": {str(k): v for k, v in chosen.items()},
            "main_cap": MAIN_CAP,
            "hot_samples_2014": int((rules["n_hot"][rules["train_years"] == "2013"] > 0).sum()),
            "main_rules": records(main_rules),
        },
        "subsets": {"shown": records(subsets[shown]), "stability": stability},
        "high_si": case_counts | {"cases": records(cases)},
        "reference_sample": reference_sample(pred, rules, process, samples, chosen[MAIN_CAP]),
    }
    (data.OUTPUTS / "3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")
    print(main_rules[["model", "rule", "held", "mae_all", "mae_rest", "big_caught", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
