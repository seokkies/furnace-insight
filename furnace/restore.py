"""가상 센서: 한 채널을 같은 시각의 다른 채널로 추정하고, 가림 시험으로 쓸 수 있는 범위를 정한다.

방법은 셋이다. hold 는 마지막 정상값 유지, one 은 짝 채널 하나의 직선 회귀, multi 는 나머지
채널 전부의 릿지 회귀다. 회귀 계수와 짝은 2013년, 방법과 제공 범위와 허용 폭은 2014년에서 정하고
2015~16년에는 그대로 적용한다. 회귀는 같은 시각의 다른 채널만 쓰므로 자기 값과 미래 값이
들어가지 않는다.

복원 불가 규칙
- 송풍량이 0 이하인 시각은 학습한 조업 범위 밖이라 모든 채널을 복원하지 않는다.
- 짝 채널(2013년 상관이 가장 큰 채널)도 이상하면 복원하지 않는다. multi 를 고른 채널도 같다.

    python -m furnace.restore
"""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from furnace import metrics
from furnace.data import CHANNELS, OUTPUTS, TOP, WALL, load_process, load_samples
from furnace.detect import COLD
from furnace.si_models import RIDGE_PENALTY, fit_models

LENGTHS = (1, 6, 24, 168)
HOT = 1500  # 확인용 임시 경계(°C)
TEMPS = TOP + WALL
YEARS = (2013, 2014, 2015, 2016)
SCENARIOS = ("single", "pair", "temps14")  # 대상만 / 대상과 짝 / 온도 14개 전부와 대상
SI_HISTORY = 168  # hgb 입력이 거슬러 가는 최대 시간
SI_EVERY = 6  # 가린 시료 시험에서 조건을 채운 시료를 몇 건마다 하나 쓸지
N_JOBS = 4


def normal_rows(process):
    """이상 칸이 하나도 없는 시각."""
    return ~abnormal_cells(process).any(axis=1)


def abnormal_cells(process):
    """시각×채널 이상 표. data.process_checks 와 1,500°C 초과에 열풍 온도(Th) 음수, 노정·노벽 온도 하한 미만을 더한 조건이다.

    뒤의 둘은 process_checks 에 넣지 않는다. 넣으면 Si 모델의 시료 제외 조건까지 바뀐다.
    """
    bad = pd.DataFrame(False, index=process.index, columns=CHANNELS)
    bad["Fb"] = process["Fb"] <= 0
    bad["CO2"], bad["H2"] = process["CO2"] < 0, process["H2"] < 0
    bad["Th"] = process["Th"] < 0
    bad[TEMPS] = (process[TEMPS] > HOT) | (process[TEMPS] == 3311.2) | (process[TEMPS] < COLD)
    return bad


def fit(process, years=(2013,)):
    """years 의 정상 시각으로 짝 채널, 직선 회귀, 릿지에 쓸 곱합을 구한다."""
    x = process.loc[normal_rows(process) & process.index.year.isin(years), CHANNELS]
    mean, std, lo, hi = x.mean(), x.std(ddof=0), x.quantile(0.005), x.quantile(0.995)
    z, y = ((x.clip(lo, hi, axis=1) - mean) / std).to_numpy(), ((x - mean) / std).to_numpy()
    r = np.corrcoef(x.to_numpy(), rowvar=False)
    strength = np.abs(r) - 2 * np.eye(len(CHANNELS))
    pair = {c: CHANNELS[j] for c, j in zip(CHANNELS, strength.argmax(1))}
    line = {c: np.polyfit(x[p], x[c], 1) for c, p in pair.items()}
    return {
        "mean": mean, "std": std, "lo": lo, "hi": hi, "zz": z.T @ z, "zy": z.T @ y, "pair": pair, "line": line,
        "pair_r": {c: float(r[j, CHANNELS.index(pair[c])]) for j, c in enumerate(CHANNELS)},
    }


def estimate(model, process, blocked):
    """blocked 가 참인 값은 먼저 지우고, 남은 같은 시각의 다른 채널로 모든 칸을 추정한다.

    값이 지워지지 않은 칸도 자기 값 없이 추정한다. 반환은 one, multi, restorable(규칙 통과 여부).
    """
    seen = process[CHANNELS].mask(blocked)
    ok = seen.notna().to_numpy()
    z = ((seen.clip(model["lo"], model["hi"], axis=1) - model["mean"]) / model["std"]).fillna(0).to_numpy()
    one = pd.DataFrame({c: np.polyval(model["line"][c], seen[p]) for c, p in model["pair"].items()}, index=seen.index)
    multi = np.full(z.shape, np.nan)
    patterns, where = np.unique(ok, axis=0, return_inverse=True)
    for k, pattern in enumerate(patterns):
        rows = np.flatnonzero(where.ravel() == k)
        for j in range(len(CHANNELS)):
            use = np.flatnonzero(pattern & (np.arange(len(CHANNELS)) != j))
            if len(use):
                a = model["zz"][np.ix_(use, use)] + RIDGE_PENALTY * np.eye(len(use))
                multi[rows, j] = z[np.ix_(rows, use)] @ np.linalg.solve(a, model["zy"][use, j])
    multi = pd.DataFrame(multi, seen.index, CHANNELS) * model["std"] + model["mean"]
    paired = np.column_stack([ok[:, CHANNELS.index(model["pair"][c])] for c in CHANNELS])
    stopped = (process["Fb"] <= 0).to_numpy()[:, None]
    restorable = pd.DataFrame(paired & ~stopped, seen.index, CHANNELS)
    return {"one": one, "multi": multi, "restorable": restorable}


def last_normal(process, blocked):
    """각 시각보다 앞선 마지막 정상값."""
    return process[CHANNELS].mask(blocked).ffill().shift(1)


def gap_hours(blocked):
    """이상이 이어진 시간(현재 시각 포함). 정상인 칸은 0. 뒤에 얼마나 더 이어질지는 쓰지 않는다."""
    b = blocked.to_numpy()
    n = np.arange(1, len(b) + 1)[:, None]
    return pd.DataFrame(n - np.maximum.accumulate(np.where(b, 0, n), axis=0), blocked.index, blocked.columns)


def blocked_columns(model, channel, scenario):
    extra = {"single": [], "pair": [model["pair"][channel]], "temps14": TEMPS}[scenario]
    return sorted({channel, *extra}, key=CHANNELS.index)


def scenario_estimates(model, process):
    """가림 조건별 추정. 열 c 는 c 를 포함해 그 조건의 채널을 모두 가렸을 때 c 의 추정이다."""
    out = {}
    for s in SCENARIOS:
        one, multi = {}, {}
        for group in {tuple(blocked_columns(model, c, s)) for c in CHANNELS}:
            blocked = pd.DataFrame(False, process.index, CHANNELS)
            blocked[list(group)] = True
            e = estimate(model, process, blocked)
            for c in CHANNELS:
                if tuple(blocked_columns(model, c, s)) == group:
                    one[c], multi[c] = e["one"][c], e["multi"][c]
        out[s] = {"one": pd.DataFrame(one)[CHANNELS], "multi": pd.DataFrame(multi)[CHANNELS]}
    return out


def window_starts(normal, year, length):
    """그해 안에서 직전 1시간과 가린 length 시간이 모두 정상인 시작 위치 전부."""
    good = (normal & (normal.index.year == year)).to_numpy().astype(int)
    total = np.concatenate([[0], np.cumsum(good)])
    s = np.arange(1, len(good) - length + 1)
    return s[total[s + length] - total[s - 1] == length + 1]


def masking_test(model, process):
    """시작점을 뽑지 않고 가능한 구간을 모두 쓴다. 겹친 구간이 많아 n_windows 는 독립 표본 수가 아니다."""
    normal, x, est = normal_rows(process), process[CHANNELS].to_numpy(), scenario_estimates(model, process)
    month = process.index.strftime("%Y-%m").to_numpy()
    rows = []
    for year in YEARS:
        for length in LENGTHS:
            s = window_starts(normal, year, length)
            cells = s[:, None] + np.arange(length)
            for j, c in enumerate(CHANNELS):
                truth = x[cells, j]
                hold = np.abs(truth - x[s - 1, j][:, None])
                for scenario in SCENARIOS:
                    pair_hidden = model["pair"][c] in blocked_columns(model, c, scenario)
                    for method in ("hold", "one", "multi"):
                        row = dict(scenario=scenario, channel=c, length=length, year=year, method=method,
                                   n_windows=len(s), n_months=len(np.unique(month[s])),
                                   infeasible=float(pair_hidden and method != "hold"))
                        if not (pair_hidden and method == "one"):
                            e = hold if method == "hold" else np.abs(truth - est[scenario][method][c].to_numpy()[cells])
                            b = metrics.block_bootstrap((hold - e).mean(1), month[s], n_boot=2000)
                            row |= dict(mae=e.mean(), p95=np.quantile(e, 0.95), gain=b["mean"], gain_lo=b["lo"], gain_hi=b["hi"])
                        rows.append(row)
    return pd.DataFrame(rows), est


def choose(errors, est, process):
    """2014년 정상 시각 전체의 MAE로 채널마다 회귀 하나를 고르고, 같은 해 잔차로 허용 폭을 정한다."""
    at = normal_rows(process) & (process.index.year == 2014)
    resid = {m: (process.loc[at, CHANNELS] - est["single"][m][at]).abs() for m in ("one", "multi")}
    method = {c: min(("one", "multi"), key=lambda m: resid[m][c].mean()) for c in CHANNELS}
    e = errors[(errors["scenario"] == "single") & (errors["year"] == 2014)].set_index(["channel", "length", "method"])
    gain = {(c, n): e.loc[(c, n, method[c])] for c in CHANNELS for n in LENGTHS}
    return {
        "method": method,
        "tolerance": {c: float(resid[method[c]][c].quantile(0.99)) for c in CHANNELS},
        "tolerance_p95": {c: float(resid[method[c]][c].quantile(0.95)) for c in CHANNELS},
        "offered": {c: [n for n in LENGTHS if gain[c, n]["gain"] > 0] for c in CHANNELS},
        "offered_lo_above_0": {c: [n for n in LENGTHS if gain[c, n]["gain_lo"] > 0] for c in CHANNELS},
    }


def restore(model, choice, process, blocked):
    """시각×채널 복원표. blocked 는 이상으로 보는 칸이며 다른 탐지 결과를 넣어도 된다.

    restored 는 정상인 칸에도 있다. 자기 값 없이 낸 추정이라 관측값과 대조할 수 있다.
    offered 는 이상인 칸 가운데 지금까지 이어진 시간에서 2014년에 직전값보다 나았던 경우다.
    이어진 시간은 1, 2~6, 7~24, 25~168시간으로 묶어 같은 이름의 가림 길이 결과를 쓴다.
    """
    e, gap, last = estimate(model, process, blocked), gap_hours(blocked), last_normal(process, blocked)
    parts = []
    for c in CHANNELS:
        can, g, pair = e["restorable"][c], gap[c], model["pair"][c]
        step = pd.Series(np.array([*LENGTHS, 0])[np.searchsorted(LENGTHS, g)], g.index)  # 0: 168시간 초과
        offered = blocked[c] & can & step.isin(choice["offered"][c])
        reason = np.select(
            [process["Fb"] <= 0, ~can, ~blocked[c], step.eq(0), ~offered],
            ["송풍량이 0 이하라 복원하지 않음", f"짝 채널 {pair} 도 이상해 복원하지 않음", "정상 기록, 복원값은 대조용",
             "이상이 168시간을 넘어 검증한 길이 밖", "2014년 시험에서 직전값보다 낫지 않음"],
            "복원값 제공",
        )
        parts.append(pd.DataFrame({
            "time": process.index, "channel": c, "observed": process[c].to_numpy(), "abnormal": blocked[c].to_numpy(),
            "restored": e[choice["method"][c]][c].where(can).to_numpy(), "method": choice["method"][c],
            "tolerance": choice["tolerance"][c], "tolerance_p95": choice["tolerance_p95"][c],
            "last_normal": last[c].to_numpy(),
            "gap_hours": g.to_numpy(), "restorable": can.to_numpy(), "offered": offered.to_numpy(), "reason": reason,
        }))
    return pd.concat(parts, ignore_index=True)


def si_samples(samples, process):
    """2015~16년 시료 가운데 cutoff 까지 169시간이 모두 정상인 것을 시간순으로 SI_EVERY 건마다 하나."""
    full = normal_rows(process).astype(int).rolling(SI_HISTORY + 1).sum().eq(SI_HISTORY + 1)
    s = samples[samples["split"] == "test"]
    s = s[full.reindex(s["process_cutoff"]).to_numpy()]
    return s.iloc[::SI_EVERY].reset_index(drop=True), len(s)


def si_masking(models, model, choice, est, samples, process):
    """시료마다 cutoff 에서 끝나는 length 시간의 채널을 원본, 빈칸, 직전값, 복원값으로 두고 Si를 다시 추정한다.

    시료별 168행을 이어 붙여 한 번에 계산한다. 가장 긴 입력 창이 168시간이라 시료끼리 섞이지 않는다.
    빈칸은 hgb 가 학습 중앙값, ridge27 이 학습 평균으로 채운다.
    """
    end = process.index.get_indexer(samples["process_cutoff"])
    at = (end[:, None] + np.arange(1 - SI_HISTORY, 1)).ravel()
    clock = pd.date_range("2000-01-01", periods=len(at), freq="h")
    base = process[CHANNELS].iloc[at].set_axis(clock)
    cutoffs = clock[SI_HISTORY - 1 :: SI_HISTORY]
    year, actual = samples["sample_time"].dt.year.to_numpy(), samples["si"].to_numpy()
    back = np.tile(np.arange(SI_HISTORY, 0, -1), len(samples))  # cutoff 행이 1
    owner = np.repeat(np.arange(len(samples)), SI_HISTORY)

    def scores(p, **key):
        rows = []
        for name in ("hgb", "ridge27"):
            pred = models[name](p, cutoffs)
            for y in (2015, 2016):
                rows.append(key | {"model": name, "year": y} | metrics.score(actual[year == y], pred[year == y]))
        return rows

    def one_case(scenario, c, length):
        cols, hide, rows = blocked_columns(model, c, scenario), back <= length, []
        for variant in ("blank", "hold", "restored"):
            p = base.copy()
            for k in cols:
                if variant == "blank":
                    fill = np.nan
                elif variant == "hold":
                    fill = process[k].to_numpy()[end - length][owner][hide]
                else:
                    fill = est["single"][choice["method"][k]][k].to_numpy()[at][hide]
                p.loc[hide, k] = fill
            rows += scores(p, scenario=scenario, channel=c, length=length, variant=variant)
            if scenario == "temps14" and variant == "hold":
                break  # 짝이 모두 가려져 복원값이 없다
        return rows

    cases = [("single", c, n) for c in CHANNELS for n in LENGTHS] + [("temps14", "Tp4", n) for n in LENGTHS]
    done = Parallel(N_JOBS, inner_max_num_threads=1)(delayed(one_case)(*case) for case in cases)
    original = pd.DataFrame(scores(base)).rename(columns={"mae": "original_mae", "big_error": "original_big_error"})
    out = pd.DataFrame([r for rows in done for r in rows])
    out = out.merge(original[["model", "year", "original_mae", "original_big_error"]], on=["model", "year"])
    out["change"] = out["mae"] - out["original_mae"]
    return out


def si_on_flagged(models, table, samples, process):
    """실제로 이상 표시된 칸을 원본, 빈칸, 복원값(나머지는 빈칸)으로 두었을 때의 Si 오차(2015~16)."""
    def wide(values):
        return pd.DataFrame(values.to_numpy().reshape(len(CHANNELS), -1).T, process.index, CHANNELS)

    bad, x = wide(table["abnormal"]), process[CHANNELS]
    blank, value = x.mask(bad), wide(table["restored"])
    versions = {"original": x, "blank": blank, "restorable": blank.fillna(value),
                "offered_only": blank.fillna(value.where(wide(table["offered"])))}
    s = samples[samples["split"] == "test"].reset_index(drop=True)
    touched = bad.any(axis=1).astype(int).rolling(4).max().reindex(s["process_cutoff"]).eq(1).to_numpy()
    out = {}
    for name in ("hgb", "ridge27"):
        for label, p in versions.items():
            pred = models[name](p, s["process_cutoff"])
            out[f"{name}_{label}"] = {
                "전체": metrics.score(s["si"], pred), "직전 4시간에 이상 칸": metrics.score(s["si"][touched], pred[touched])}
    return out


def summarize(model, choice, errors, table, process):
    e = errors.set_index(["scenario", "year", "channel", "length", "method"])
    offered = [(c, n) for c in CHANNELS for n in choice["offered"][c]]
    kept = {y: sum(e.loc[("single", y, c, n, choice["method"][c]), "gain"] > 0 for c, n in offered) for y in (2015, 2016)}
    better = {  # 짝까지, 또는 온도 14개를 함께 가려도 multi 가 2014년 직전값보다 나은 조합 수
        s: int((e.loc[(s, 2014)].xs("multi", level="method")["gain"] > 0).sum()) for s in SCENARIOS}
    t = table[table["time"].dt.year >= 2014]
    normal = t[t["time"].map(normal_rows(process))]
    over = (normal["observed"] - normal["restored"]).abs() > normal["tolerance"]
    share = over.groupby([normal["channel"], normal["time"].dt.year]).mean().unstack()
    bad = table[table["abnormal"]]
    x = process[normal_rows(process)]
    return {
        "학습·선택·평가": "2013 학습, 2014 방법·제공 범위·허용 폭, 2015~16 고정 평가",
        "조합 수": len(CHANNELS) * len(LENGTHS),
        "제공 조합 수": len(offered),
        "제공 조합 수(길이별)": {str(n): sum(k == n for _, k in offered) for n in LENGTHS},
        "제공 중 2014 월 재표집 하한도 0 초과": sum(len(v) for v in choice["offered_lo_above_0"].values()),
        "제공 중 이후에도 직전값보다 나음": {str(y): int(v) for y, v in kept.items()},
        "multi 가 2014 직전값보다 나은 조합(가림 조건별)": better,
        "채널별": {c: {"method": choice["method"][c], "pair": model["pair"][c], "pair_r_2013": model["pair_r"][c],
                    "offered_hours": choice["offered"][c], "tolerance_p99_2014": choice["tolerance"][c],
                    "tolerance_p95_2014": choice["tolerance_p95"][c],
                    "정상 시각 중 허용 폭 초과 비율": {str(y): float(share.loc[c, y]) for y in share}} for c in CHANNELS},
        "정상 시각 허용 폭 초과 비율(전 채널)": {str(y): float(v) for y, v in over.groupby(normal["time"].dt.year).mean().items()},
        "실제 이상 칸": {"칸 수": len(bad), "복원 불가율": float(1 - bad["restorable"].mean()),
                    "사유별": {k: int(v) for k, v in bad["reason"].str.replace(r"짝 채널 \w+ 도", "짝 채널도", regex=True).value_counts().items()}},
        "계산식 관계(정상 시각 절대차 99백분위)": {
            "dP-(Ph-Pt)": float((x["dP"] - x["Ph"] + x["Pt"]).abs().quantile(0.99)),
            "dP-(dPu+dPl)": float((x["dP"] - x["dPu"] - x["dPl"]).abs().quantile(0.99))},
    }


def main():
    process, samples = load_process(), load_samples()
    model = fit(process)
    errors, est = masking_test(model, process)
    choice = choose(errors, est, process)
    table = restore(model, choice, process, abnormal_cells(process))
    table.to_parquet(OUTPUTS / "2_restored.parquet", index=False)
    single = errors["scenario"].eq("single")
    errors["chosen"] = errors["method"].eq(errors["channel"].map(choice["method"]))
    errors["offered"] = single & errors["chosen"] & np.array([n in choice["offered"][c] for c, n in zip(errors["channel"], errors["length"])])
    errors.to_csv(OUTPUTS / "2_restore_errors.csv", index=False, encoding="utf-8-sig")

    models = fit_models(samples, process)
    picked, eligible = si_samples(samples, process)
    si = si_masking(models, model, choice, est, picked, process)
    si["offered"] = si["scenario"].eq("single") & np.array([n in choice["offered"][c] for c, n in zip(si["channel"], si["length"])])
    si.to_csv(OUTPUTS / "2_restore_si.csv", index=False, encoding="utf-8-sig")

    out = summarize(model, choice, errors, table, process)
    mean = si.groupby(["scenario", "offered", "length", "model", "year", "variant"])["change"].mean()
    out["가린 시료 Si"] = {
        "조건 충족 시료": eligible, "사용 시료": {str(k): int(v) for k, v in picked["sample_time"].dt.year.value_counts().items()},
        "원본 MAE": {f"{m}_{y}": float(v) for (m, y), v in si.groupby(["model", "year"])["original_mae"].first().items()},
        "MAE 변화(채널 평균, %p)": {"/".join(map(str, k)): float(v) for k, v in mean.items()},
    }
    out["이상 칸 처리별 Si(2015~16)"] = si_on_flagged(models, table, samples, process)
    (OUTPUTS / "2_restore_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "채널별"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
