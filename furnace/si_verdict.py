"""Si 추정 판정표: 시료×모델마다 추정을 보류할지 표시할지를 사유와 함께 적는다.

보류 규칙은 셋이고 하나라도 걸리면 보류한다.

    채널 판단 보류   입력 4시간에 센서 판정이 "판단 보류"인 칸이 있다
    추정 음수       추정이 0보다 작다
    모델 차이       hgb 와 ridge27 의 차이가 2014년 90% 분위를 넘거나, 빈 추정이 있어 차이를 낼 수 없다

보류하지 않은 추정은 표시한다. 표시는 추정이 맞는다는 뜻이 아니라 위 규칙에 걸리지 않았다는 뜻이다.

채널 판정은 두 모델 모두 process_cutoff 에서 끝나는 정시 4행으로 본다. ridge27 의 입력이 정확히 이 창이다.
hgb 는 168시간 평균까지 쓰므로 그 앞 164행에 판단 보류 칸이 있으면 보류하지 않고 사유에만 남긴다.
168시간 창으로 보류했을 때의 비율은 요약에 함께 낸다.

판정에는 실측 Si 를 쓰지 않는다. 모델 차이의 기준과 구간 폭은 si_eval 이 2014년에 정한 것을 가져온다.
실측은 요약에서 성적을 잴 때만 붙인다.

    python -m furnace.si_verdict    # baseline, sensor_verdict, si_eval 의 결과가 먼저 있어야 한다
"""
import json

import numpy as np
import pandas as pd

from furnace import metrics, si_eval
from furnace.data import CHANNELS, OUTPUTS
from furnace.sensor_verdict import CAUTION, CHECK, HOLD, USE

MODELS = ["hgb", "ridge27"]
INPUT_HOURS = 4
WITHHELD, SHOWN = "보류", "표시"
CHANNEL_RULE = "채널 판단 보류"
RULES = [CHANNEL_RULE, "추정 음수", "모델 차이"]
REFERENCE = "S201603010010"


# ---------------------------------------------------------------- 판정
def verdict_grid(sensor):
    """센서 판정표를 시각 × CHANNELS 표로 편다. 빠진 칸이나 시각이 있으면 오류로 알린다."""
    grid = sensor.set_index(["time", "channel"])["verdict"].unstack("channel").sort_index()[CHANNELS]
    if not grid.isin([USE, CAUTION, CHECK, HOLD]).all(axis=None) or (grid.index.to_series().diff().iloc[1:] != pd.Timedelta("1h")).any():
        raise ValueError("센서 판정표에 빈 칸, 모르는 판정, 빠진 시각이 있다")
    return grid


def window_positions(grid, cutoffs, newest, oldest):
    """cutoff 행을 1번째로 세어 newest~oldest 번째 행의 위치(시료 × 행). 최근 행이 앞에 온다."""
    end = grid.index.get_indexer(pd.DatetimeIndex(cutoffs))
    if (end < oldest - 1).any():
        raise ValueError("센서 판정이 창을 다 채우지 못하는 시료가 있다")
    return end[:, None] - np.arange(newest - 1, oldest)


def seen(grid, cutoffs, verdict, newest=1, oldest=INPUT_HOURS):
    """창 안에 그 판정이 한 칸이라도 있는지(시료 × 채널)."""
    return (grid == verdict).to_numpy()[window_positions(grid, cutoffs, newest, oldest)].any(axis=1)


def names(row, limit=3):
    chosen = [c for c, hit in zip(CHANNELS, row) if hit]
    return ", ".join(chosen[:limit]) + (f" 등 {len(chosen)}개 채널" if len(chosen) > limit else "")


def latest_hold(grid, cutoffs, rows):
    """판단 보류 칸이 있는 시료(rows)마다 입력 4시간에서 가장 최근 칸의 (시각, 채널)."""
    at = window_positions(grid, cutoffs, 1, INPUT_HOURS)
    held = (grid == HOLD).to_numpy()
    out = {}
    for i in rows:
        hour, channel = np.argwhere(held[at[i]])[0]
        out[i] = grid.index[at[i, hour]], CHANNELS[channel]
    return out


def explain(estimate, gap, limit, hits, review, earlier, quote):
    """한 행의 사유. 판정에 쓰지 않은 앞선 판단 보류 칸은 둘째 문장에 따로 적는다. review 는 {판정: 채널 이름}, quote 는 (시각, 채널, 센서 판정 사유)다."""
    look = ", ".join(f"{v}({k})" for k, v in review.items() if v)
    note = f" 입력 4시간보다 앞선 168시간 안의 판단 보류 칸({earlier})은 판정에 쓰지 않았다." if earlier else ""
    if not any(hits):
        state = f"입력 4시간에 확인할 채널이 있으나({look})" if look else "입력 4시간의 채널이 모두 사용 판정이고"
        return f"{state} 추정이 음수가 아니며 두 모델의 차이 {gap:.5f}%p가 기준 {limit:.5f}%p 이내라 추정을 표시한다.{note}"
    why = []
    if hits[0]:
        time, channel, text = quote
        why.append(f"입력 4시간의 판단 보류 채널({time:%Y-%m-%d %H시} {channel}: {text.rstrip('.')})")
    if hits[1]:
        why.append(f"음수 추정({estimate:.4f}%)")
    if hits[2]:
        why.append("모델 차이(빈 추정이 있어 계산하지 못함)" if np.isnan(gap) else f"모델 차이({gap:.5f}%p, 기준 {limit:.5f}%p)")
    tail = f"보류하며, 함께 확인할 채널은 {look}이다." if look else "보류한다."
    return ", ".join(why) + " 때문에 추정을 " + tail + note


def judge(rules, sensor, widths, limits):
    """판정표. widths 는 {모델: (아래 폭, 위 폭)}, limits 는 si_eval.thresholds 의 결과다.

    한 채널이 4시간 안에 여러 판정을 받았으면 무거운 쪽(판단 보류, 대조 필요, 주의 순)에만 적는다.
    """
    rules = rules.reset_index(drop=True)
    cutoffs, grid = rules["process_cutoff"], verdict_grid(sensor)
    held = seen(grid, cutoffs, HOLD)
    check = seen(grid, cutoffs, CHECK) & ~held
    caution = seen(grid, cutoffs, CAUTION) & ~held & ~check
    older = seen(grid, cutoffs, HOLD, INPUT_HOURS + 1, si_eval.WINDOW)

    reasons = sensor[sensor["verdict"] == HOLD].set_index(["time", "channel"])["reason"]
    quotes = {i: (*key, reasons[key]) for i, key in latest_hold(grid, cutoffs, np.flatnonzero(held.any(axis=1))).items()}
    parts = []
    for m in MODELS:
        own = si_eval.holds(rules, m, limits)
        hits = np.column_stack([held.any(axis=1)] + [own[r] for r in RULES[1:]]).astype(bool)
        out = rules[["sample_id", "sample_time", "process_cutoff"]].assign(model=m, train_years=rules["train_years"], estimate=rules[m])
        out["low90"], out["high90"] = out["estimate"] + widths[m][0], out["estimate"] + widths[m][1]
        out["verdict"] = np.where(hits.any(axis=1), WITHHELD, SHOWN)
        out["hold_rules"] = si_eval.names_where(pd.DataFrame(hits, columns=RULES))
        out["hold_channels"] = si_eval.names_where(pd.DataFrame(held, columns=CHANNELS))
        out["review_channels"] = si_eval.names_where(pd.DataFrame(check | caution, columns=CHANNELS))
        out["reason"] = [
            explain(
                estimate, gap, limits["model_gap"], hits[i], {CHECK: names(check[i]), CAUTION: names(caution[i])},
                names(older[i]) if m == "hgb" else "", quotes.get(i),
            )
            for i, (estimate, gap) in enumerate(zip(rules[m], rules["model_gap"]))
        ]
        parts.append(out)
    out = pd.concat(parts).sort_values(["sample_time", "model"], kind="stable", ignore_index=True)
    if out.duplicated(["sample_id", "model"]).any():
        raise ValueError("같은 시료와 모델의 행이 둘 이상이다")
    return out


# ---------------------------------------------------------------- 요약
def performance(d):
    """보류·표시의 성적과 같은 수를 무작위로 보류했을 때의 비교. 큰 오류는 metrics.BIG_ERROR 기준이다."""
    e = metrics.abs_error(d["si"], d["estimate"])
    big, hold = metrics.is_big_error(d["si"], d["estimate"]), (d["verdict"] == WITHHELD).to_numpy()
    r = si_eval.compare_with_random(e, big, hold, si_eval.month_of(d["sample_time"]))
    out = {"n": r["n"], "held": r["held"], "held_rate": r["held_rate"], "mae_all": r["mae_all"], "big_all": r["big_all"]}
    if not 0 < r["held"] < r["n"]:
        return out
    return out | {
        "mae_held": r["mae_held"], "mae_shown": r["mae_rest"], "big_held": r["big_caught"], "big_shown": r["big_rest"],
        "big_held_if_random": r["big_caught"] - r["big_excess"],
        "big_shown_if_random": r["big_all"] - r["big_caught"] + r["big_excess"],
        "random_mae_shown": [r["random_mae_lo"], r["random_mae_hi"]],
        "mae_change": r["mae_change"], "mae_change_month_block": [r["mae_change_lo"], r["mae_change_hi"]],
        "held_months": r["held_months"], "top_month": r["top_month"], "top_month_share": r["top_month_share"],
    }


def rule_counts(d):
    hit = {r: d["hold_rules"].str.split(",").map(lambda v, r=r: r in v) for r in RULES}
    return {
        "any": {r: int(v.sum()) for r, v in hit.items()},
        "exact": {"+".join(k.split(",")): int(n) for k, n in d.loc[d["hold_rules"] != "", "hold_rules"].value_counts().sort_index().items()},
    }


def sensor_by_hold(d):
    """센서 이상은 입력 4시간에 "사용"이 아닌 칸이 하나라도 있는 것이다."""
    odd, hold = (d["hold_channels"] != "") | (d["review_channels"] != ""), d["verdict"] == WITHHELD
    return {
        f"센서 이상 {'있음' if a else '없음'}": {WITHHELD: int((hold & (odd == a)).sum()), SHOWN: int((~hold & (odd == a)).sum())}
        for a in (True, False)
    }


def window_choice(d, sensor):
    """hgb 의 채널 판정 창을 4시간 대신 168시간으로 뒀을 때의 보류율과, 그때만 보류되는 시료의 성적."""
    grid, d = verdict_grid(sensor), d[d["model"] == "hgb"].reset_index(drop=True)
    wide = seen(grid, d["process_cutoff"], HOLD, 1, si_eval.WINDOW).any(axis=1)
    hold = (d["verdict"] == WITHHELD).to_numpy()
    out = {}
    for name, k in si_eval.period_masks(d["sample_time"]).items():
        extra = d[k & wide & ~hold]
        out[name] = {
            "channel_rule_rate_4h": float(d.loc[k, "hold_channels"].ne("").mean()), "channel_rule_rate_168h": float(wide[k].mean()),
            "held_rate_4h": float(hold[k].mean()), "held_rate_168h": float((hold | wide)[k].mean()),
            "held_only_by_168h": len(extra),
            "mae_held_only_by_168h": float(metrics.abs_error(extra["si"], extra["estimate"]).mean()) if len(extra) else None,
            "big_held_only_by_168h": int(metrics.is_big_error(extra["si"], extra["estimate"]).sum()),
        }
    return out


def high_si(d):
    """2015~16년 실측 0.8% 이상 시료의 큰 오류가 보류와 표시에 나뉜 수."""
    d = d[(d["sample_time"].dt.year >= 2015) & (d["si"] >= si_eval.HIGH_SI)]
    big, hold = metrics.is_big_error(d["si"], d["estimate"]), (d["verdict"] == WITHHELD).to_numpy()
    return {"n": len(d), "held": int(hold.sum()), "big": int(big.sum()), "big_held": int(big[hold].sum()), "big_shown": int(big[~hold].sum())}


def summarize(out, sensor, actual, widths, limits):
    """actual 은 sample_id 와 si 두 열이다."""
    d = out.merge(actual, on="sample_id", how="left", validate="m:1")
    by = {m: {p: d[(d["model"] == m) & k] for p, k in si_eval.period_masks(d["sample_time"]).items()} for m in MODELS}
    each = lambda f: {m: {p: f(v) for p, v in parts.items()} for m, parts in by.items()}
    return {
        "definitions": {
            "rules": RULES,
            "model_gap_limit": limits["model_gap"],
            "model_gap_limit_from": f"2014년 시료의 모델 차이 {1 - si_eval.MAIN_CAP:.0%} 분위. 넘을 때만 보류",
            "interval90_add": {m: list(v) for m, v in widths.items()},
            "channel_window": "process_cutoff 에서 끝나는 정시 4행. hgb 의 5~168번째 행은 사유에만 남김",
            "train": "2014년 추정은 2013년 학습, 2015~16년 추정은 2013~14년 학습",
            "in_sample": "모델 차이의 기준을 2014년에서 정했으므로 2014년 보류율은 확인용이 아니다",
            "big_error": f"절대오차를 소수 10자리로 반올림해 {metrics.BIG_ERROR:.2f}%p 초과",
            "if_random": "같은 수를 무작위로 보류할 때의 기대 건수(전체 큰 오류 비율 × 건수)",
            "random_mae_shown": "같은 수를 무작위로 보류하기를 2,000번 되풀이한 표시 MAE 의 95% 범위",
            "mae_change_month_block": "표시 MAE - 전체 MAE 의 월 블록 재표집 95% 구간. 비교 수로 보정하지 않았다",
            "sensor_by_hold": sensor_by_hold.__doc__,
        },
        "by_model_period": each(performance),
        "rule_counts": each(rule_counts),
        "sensor_by_hold": each(sensor_by_hold),
        "hgb_window_choice": window_choice(d, sensor),
        "high_si": {m: high_si(d[d["model"] == m]) for m in MODELS},
        "reference_sample": si_eval.records(out[out["sample_id"] == REFERENCE]),
    }


def load_inputs():
    """추정과 보류 후보값, 센서 판정표, 90% 구간 폭, 2014년에 정한 기준."""
    rules = pd.read_parquet(OUTPUTS / "3_rule_inputs.parquet")
    sensor = pd.read_parquet(OUTPUTS / "2_sensor_verdict.parquet", columns=["time", "channel", "verdict", "reason"])
    table = pd.read_csv(OUTPUTS / "3_intervals.csv", encoding="utf-8-sig", float_precision="round_trip")
    table = table[table["level"] == 90].drop_duplicates("model").set_index("model")
    widths = {m: (float(table.loc[m, "add_lo"]), float(table.loc[m, "add_hi"])) for m in MODELS}
    limits = si_eval.thresholds(rules[rules["sample_time"].dt.year == 2014], si_eval.MAIN_CAP)
    return rules, sensor, widths, limits


def main():
    rules, sensor, widths, limits = load_inputs()
    out = judge(rules, sensor, widths, limits)
    out.to_parquet(OUTPUTS / "3_si_verdict.parquet", index=False)

    actual = pd.read_parquet(OUTPUTS / "0_predictions.parquet", columns=["sample_id", "si"])
    summary = summarize(out, sensor, actual, widths, limits)
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False, default=lambda v: v.item())
    (OUTPUTS / "3_si_verdict_summary.json").write_text(text, "utf-8")
    rows = [{"model": m, "period": p} | r for m, v in summary["by_model_period"].items() for p, r in v.items()]
    print(pd.DataFrame(rows).iloc[:, :13].to_string(index=False))


if __name__ == "__main__":
    main()
