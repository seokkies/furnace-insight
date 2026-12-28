"""점검 사유 표시, 기준 보정, 오류 주입 시험.

표시는 값을 다시 볼 이유이고 고장 판정이 아니다. 원본 값은 지우거나 고치지 않는다.
기준은 채널마다 2013년 분포에서 정하고, 2014년에 사유별 표시 몫(BUDGET)을 넘으면 넘지 않을 때까지
넓힌 뒤 고정한다. 2015~2016년 자료는 기준을 정하는 데 쓰지 않는다.
"""
import json

import numpy as np
import pandas as pd

from furnace import data, events, metrics

LIMIT = 0.01  # 2014년 표시 비율(채널 x 시간)의 상한
BUDGET = 0.002  # 채널마다 stuck, jump, out_of_range, local 각각에 주는 몫. 나머지는 고정 규칙이 쓴다
HOT = 1500.0  # 검토용 임시 경계
COLD = -30.0  # 노정·노벽 온도의 검토용 임시 하한(°C). 송풍이 멈춰 식어도 기온 아래로는 내려가지 않는다
BELOW_ZERO = ["CO2", "H2", "Th"]  # 음수면 표시. 차압(dP, dPu, dPl)의 작은 음수는 영점 차이일 수 있어 뺀다
LOCAL_WINDOWS = [24, 72, 168]  # 국소 이탈의 과거 창 후보(시간)

REASONS = {
    "missing": "값이 없음",
    "duplicate_time": "같은 시각이 두 번 이상 기록됨",
    "stuck": "같은 값이 기준 시간 이상 이어짐",
    "jump": "직전 1시간 변화가 기준보다 큼",
    "physical": "물리 범위 위반(송풍량 0 이하, CO2·H2·열풍 온도 음수, 노정·노벽 온도 -30도 미만)",
    "over_1500": "온도 1,500도 초과",
    "out_of_range": "2013년 최소~최대(2014년 보정 여유 포함) 밖",
    "local": "직전 창의 중앙값에서 중앙절대편차 배수 이상 벗어남",
}

KINDS = ["편향", "점진 이동", "급등", "고정", "결측", "잡음"]
STRENGTHS = [1, 3, 6]  # 채널의 2013년 흩어짐 배수
DURATIONS = [6, 24, 72, 168]  # 시간. 급등은 1, 3
SEEDS = [42, 43, 44, 45, 46]  # 주입 위치를 바꿔 흔들림을 본다. 대표값은 첫 번째
PER_CELL = 20  # 채널·종류·강도·지속 시간 조합마다 주입하는 창의 수


# ---- 통계량: 행은 계열(채널 또는 주입 창), 열은 시각. 시각 t 의 값은 t 까지의 기록만 쓴다.

def run_length(x):
    """같은 값이 몇 번째 이어지는지. 값이 없으면 0."""
    out = np.ones(x.shape, int)
    for t in range(1, x.shape[1]):
        out[:, t] = np.where(x[:, t] == x[:, t - 1], out[:, t - 1] + 1, 1)
    return np.where(np.isnan(x), 0, out)


def past_median_mad(x, window):
    """시각 t 의 직전 window 시간(t 제외) 중앙값과 MAD. 앞이 모자라거나 절반 넘게 비면 NaN."""
    med = np.full(x.shape, np.nan)
    mad = np.full(x.shape, np.nan)
    if x.shape[1] <= window:
        return med, mad
    for i, row in enumerate(x):
        past = np.lib.stride_tricks.sliding_window_view(row, window)[:-1]
        gap = np.isnan(past)
        if gap.any():
            past = np.where((gap.mean(axis=1) > 0.5)[:, None], 0.0, past)
            m = np.nanmedian(past, axis=1)
            d = np.nanmedian(np.abs(past - m[:, None]), axis=1)
            m[gap.mean(axis=1) > 0.5] = d[gap.mean(axis=1) > 0.5] = np.nan
        else:
            m = np.median(past, axis=1)
            d = np.median(np.abs(past - m[:, None]), axis=1)
        med[i, window:], mad[i, window:] = m, d
    return med, mad


def _jump(x):
    return np.abs(np.diff(x, axis=1, prepend=np.nan))


def _deviation(x, med, mad, floor):
    return np.abs(x - med) / np.maximum(mad, floor)


def _excess(x, low, high):
    """2013년 최소~최대를 벗어난 크기. 안쪽이면 음수."""
    return np.maximum(low - x, x - high)


def _cut(values, share):
    """values > 기준인 비율이 share 이하가 되는 가장 작은 관측값."""
    v = values[~np.isnan(values)]
    return float(np.quantile(v, 1 - share, method="higher"))


def fit_rules(process, window):
    """채널별 기준. 2013년에서 정하고 2014년 표시 몫에 맞춰 넓히기만 한다."""
    x = process.to_numpy(float).T
    train, tune = (process.index.year == 2013), (process.index.year == 2014)
    med, mad = past_median_mad(x, window)
    run, jump = run_length(x), _jump(x)
    rows = []
    for c, name in enumerate(process.columns):
        v = x[c, train]
        spread = float(np.diff(np.quantile(v, [0.16, 0.84]))[0] / 2)
        floor = float(np.nanmedian(mad[c, train])) or spread  # 값이 거의 안 변한 창에서 나눗셈이 터지지 않게
        z = _deviation(x[c], med[c], mad[c], floor)
        low, high = float(v.min()), float(v.max())
        margin = max(0.0, _cut(_excess(x[c], low, high)[tune], BUDGET))
        rows.append(
            {
                "channel": name, "spread": spread, "train_low": low, "train_high": high, "margin": margin,
                "low": low - margin, "high": high + margin,
                "stuck_hours": int(max(run[c, train].max(), _cut(run[c, tune].astype(float), BUDGET))) + 1,
                "jump": max(_cut(jump[c, train], BUDGET), _cut(jump[c, tune], BUDGET)),
                "local_k_2013": _cut(z[train], BUDGET),
                "local_k": max(_cut(z[train], BUDGET), _cut(z[tune], BUDGET)),
                "mad_floor": floor,
            }
        )
    return pd.DataFrame(rows).set_index("channel")


def check(x, rules, window, start=0):
    """사유별 (표시 여부, 비교한 값, 허용 하한, 허용 상한). rules 의 행은 x 의 행과 짝이다.

    start 열부터 결과를 돌려준다. 그 앞은 과거 창으로만 쓴다. 판정은 기준을 정할 때와 같은 식으로 한다.
    허용 범위 열로 다시 비교하면 경계에 걸친 값이 부동소수점 때문에 달라질 수 있다.
    """
    names = rules.index.to_numpy()
    col = lambda name: rules[name].to_numpy(float)[:, None]
    wide = lambda name: np.broadcast_to(col(name), x.shape)
    nothing = np.full_like(x, np.nan)
    med, mad = nothing.copy(), nothing.copy()
    cut = max(0, start - window)
    med[:, cut:], mad[:, cut:] = past_median_mad(x[:, cut:], window)
    half = col("local_k") * np.maximum(mad, col("mad_floor"))
    before = np.concatenate([nothing[:, :1], x[:, :-1]], axis=1)
    run = run_length(x).astype(float)
    fb = (names == "Fb")[:, None]
    below = np.isin(names, BELOW_ZERO)[:, None]
    temperature = np.isin(names, data.TOP + data.WALL)[:, None]
    out = {
        "missing": (np.isnan(x), x, nothing, nothing),
        "stuck": (run >= col("stuck_hours"), run, nothing, wide("stuck_hours") - 1),
        "jump": (_jump(x) > col("jump"), x, before - col("jump"), before + col("jump")),
        "physical": ((fb & (x <= 0)) | (below & (x < 0)) | (temperature & (x < COLD)), x, np.where(temperature, COLD, np.zeros_like(x)), nothing),
        "over_1500": (temperature & (x > HOT), x, nothing, np.full_like(x, HOT)),
        "out_of_range": (_excess(x, col("train_low"), col("train_high")) > col("margin"), x, wide("low"), wide("high")),
        "local": (_deviation(x, med, mad, col("mad_floor")) > col("local_k"), x, med - half, med + half),
    }
    return {k: tuple(a[:, start:] for a in v) for k, v in out.items()}


def flag_table(process, rules, window):
    """시각 x 채널의 점검 사유 표. 한 칸에 사유가 여럿이면 여러 행이다.

    value 는 원본 값, measured 는 기준과 견준 값(stuck 만 이어진 시간, 나머지는 원본 값),
    allowed_low / allowed_high 는 measured 의 허용 범위다.
    """
    repeated = process.index[process.index.duplicated()].unique()
    grid = process[~process.index.duplicated()].sort_index().asfreq("h")  # 빠진 시각은 결측으로 남긴다
    x = grid.to_numpy(float).T
    parts = []
    for flag, (hit, measured, low, high) in check(x, rules.loc[grid.columns], window).items():
        c, t = np.nonzero(hit)
        parts.append(
            pd.DataFrame(
                {
                    "time": grid.index[t], "channel": grid.columns[c], "flag": flag, "value": x[c, t],
                    "measured": measured[c, t], "allowed_low": low[c, t], "allowed_high": high[c, t],
                }
            )
        )
    if len(repeated):
        twice = grid.loc[repeated].rename_axis("time").reset_index().melt("time", var_name="channel")
        parts.append(twice.assign(flag="duplicate_time", measured=twice["value"], allowed_low=np.nan, allowed_high=np.nan))
    out = pd.concat([p for p in parts if len(p)], ignore_index=True)
    out["reason"] = out["flag"].map(REASONS)
    out["channel"] = out["channel"].astype(str)
    return out.sort_values(["time", "channel", "flag"], ignore_index=True)


def flag_rate(flags, process, by_channel=False):
    """사유가 하나라도 붙은 칸 / 전체 칸. 같은 칸의 여러 사유는 한 번만 센다."""
    cells = flags[["time", "channel"]].drop_duplicates()
    cells = cells[cells["time"].isin(process.index)]
    if by_channel:
        return cells["channel"].value_counts().reindex(process.columns, fill_value=0) / len(process)
    return len(cells) / process.size


# ---- 오류 주입

def cells():
    """주입 조합: (종류, 강도, 지속 시간). 고정과 결측에는 강도가 없다."""
    out = [(k, s, d) for d in DURATIONS for k in ("편향", "점진 이동", "잡음") for s in STRENGTHS]
    out += [(k, np.nan, d) for d in DURATIONS for k in ("고정", "결측")]
    return out + [("급등", s, d) for d in (1, 3) for s in STRENGTHS]


def corrupt(x, kind, size, start, rng):
    """x(계열 x 시각)의 start 열부터 끝까지 오류를 넣은 복사본. size 는 부호를 포함한 원래 단위의 크기."""
    out = x.copy()
    n = x.shape[1] - start
    size = np.asarray(size, float)[:, None]
    if kind in ("편향", "급등"):
        out[:, start:] += size
    elif kind == "점진 이동":
        out[:, start:] += size * np.arange(1, n + 1) / n
    elif kind == "잡음":
        out[:, start:] += np.abs(size) * rng.standard_normal((len(x), n))
    elif kind == "고정":
        out[:, start:] = x[:, [start - 1]]
    elif kind == "결측":
        out[:, start:] = np.nan
    else:
        raise ValueError(kind)
    return out


def inject(process, rules, window, period, seed, original):
    """주입 창마다 한 행. 한 번에 한 채널의 한 창만 바꾸고 그 창 안의 첫 표시를 찾는다.

    original 은 원본의 표시 여부(채널 x 시각)다. 창 안에 원본 표시가 하나라도 있으면 original_flagged 로
    구분한다. 그런 창의 탐지는 주입 때문인지 알 수 없다.
    같은 지속 시간의 조합은 같은 위치와 부호를 쓴다. 종류와 강도의 차이가 위치 차이와 섞이지 않는다.
    """
    x = process.to_numpy(float).T
    context = max(window, int(rules["stuck_hours"].max())) + 1
    hours = np.flatnonzero((process.index >= period[0]) & (process.index <= period[1]))
    rng = np.random.default_rng(seed)
    channel = np.repeat(np.arange(len(x)), PER_CELL)
    local = rules.iloc[channel]
    place, rows = {}, []
    for kind, strength, n in cells():
        if n not in place:
            first = max(hours[0], context)
            place[n] = rng.integers(first, hours[-1] - n + 2, len(channel)), rng.choice([-1, 1], len(channel))
        start, sign = place[n]
        take = start[:, None] + np.arange(-context, n)
        size = sign * (0 if np.isnan(strength) else strength) * local["spread"].to_numpy()
        broken = corrupt(x[channel[:, None], take], kind, size, context, rng)
        hit = {k: v[0] for k, v in check(broken, local, window, context).items()}
        any_hit = np.logical_or.reduce(list(hit.values()))
        found, at = any_hit.any(axis=1), any_hit.argmax(axis=1)
        reasons = [",".join(k for k in hit if hit[k][i, at[i]]) if found[i] else "" for i in range(len(start))]
        rows.append(
            pd.DataFrame(
                {
                    "seed": seed, "kind": kind, "strength": strength, "duration_h": n,
                    "channel": process.columns[channel], "start": process.index[start], "sign": sign,
                    "original_flagged": original[channel[:, None], start[:, None] + np.arange(n)].any(axis=1),
                    "detected": found, "delay_h": np.where(found, at, np.nan), "first_flag": reasons,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def injection_rates(table, by):
    """원본 표시가 없던 창의 탐지율과 지연. 원본이 이미 표시되던 창은 개수와 비율만 낸다."""
    out = []
    for key, g in table.groupby(by, sort=False, dropna=False):
        clean = g[~g["original_flagged"]]
        delay = clean["delay_h"].dropna()
        row = dict(zip(by, key))
        row |= {
            "windows": len(g), "original_flagged": int(g["original_flagged"].sum()), "clean": len(clean),
            "detected": int(clean["detected"].sum()), "rate": float(clean["detected"].mean()),
            "delay_median_h": float(delay.median()) if len(delay) else None,
            "delay_p90_h": float(delay.quantile(0.9)) if len(delay) else None,
        }
        out.append({k: None if isinstance(v, float) and np.isnan(v) else v for k, v in row.items()})
    return out


def original_mask(flags, process):
    mask = np.zeros((process.shape[1], len(process)), bool)
    mask[process.columns.get_indexer(flags["channel"]), process.index.get_indexer(flags["time"])] = True
    return mask


def choose_window(process):
    """국소 이탈의 과거 창을 2014년 주입 시험으로 고른다.

    선택 규칙: 세 창 모두에서 원본 표시가 없던 주입 창만 두고, 결측을 뺀 다섯 종류 탐지율의 평균이
    가장 높은 창. 2015~2016년은 보지 않는다.
    """
    period = pd.Timestamp("2014-01-01"), pd.Timestamp("2014-12-31 23:00")
    until = process.loc[: period[1]]
    tables = {}
    for w in LOCAL_WINDOWS:
        rules = fit_rules(until, w)
        mask = original_mask(flag_table(until, rules, w), until)
        runs = [inject(until, rules, w, period, s, mask) for s in SEEDS]
        tables[w] = pd.concat(runs, ignore_index=True)
    key = ["seed", "kind", "strength", "duration_h", "channel", "start", "sign"]
    if not all(t[key].equals(tables[LOCAL_WINDOWS[0]][key]) for t in tables.values()):
        # 과거 창이나 고정값 기준이 달라 시작 가능 위치가 다르면 같은 주입끼리 비교할 수 없다
        raise ValueError("창 후보마다 주입 위치가 다르다")
    dirty = np.logical_or.reduce([t["original_flagged"] for t in tables.values()])
    rates = {
        w: t[~dirty & (t["kind"] != "결측")].groupby("kind")["detected"].mean().to_dict() for w, t in tables.items()
    }
    best = max(LOCAL_WINDOWS, key=lambda w: np.mean(list(rates[w].values())))
    return best, {str(w): {"mean": float(np.mean(list(r.values()))), **r} for w, r in rates.items()}


# ---- 실행

def _with_interval(table, seed=SEEDS[0]):
    """종류별 탐지율. 구간은 채널을 통째로 다시 뽑은 95%, seed_min/max 는 주입 위치를 바꾼 범위."""
    main = injection_rates(table[table["seed"] == seed], ["kind"])
    for row in main:
        g = table[(table["kind"] == row["kind"]) & ~table["original_flagged"]]
        m = g[g["seed"] == seed]
        ci = metrics.block_bootstrap(m["detected"], m["channel"], n_boot=5000)
        seeds = g.groupby("seed")["detected"].mean()
        row |= {"ci_lo": ci["lo"], "ci_hi": ci["hi"], "seed_min": float(seeds.min()), "seed_max": float(seeds.max())}
    return main


def run(process):
    """모든 표와 요약을 만든다."""
    window, window_trial = choose_window(process)
    rules = fit_rules(process, window)
    flags = flag_table(process, rules, window)
    years = process.index.year
    rate = {str(y): flag_rate(flags, process[years == y]) for y in (2013, 2014, 2015, 2016)}
    if rate["2014"] > LIMIT:
        raise ValueError(f"2014년 표시 비율 {rate['2014']:.4f} 이 상한 {LIMIT} 을 넘는다")

    table = events.group_events(flags)
    long_hot = table[(table["flag"] == "over_1500") & (table["hours"] >= 24)]
    relation, relation_overview = events.relations(process, long_hot, flags)

    period = pd.Timestamp("2015-01-01"), process.index[-1]
    mask = original_mask(flags, process)
    injected = pd.concat([inject(process, rules, window, period, s, mask) for s in SEEDS], ignore_index=True)
    first = injected[injected["seed"] == SEEDS[0]]
    group = np.select(
        [first["channel"].isin(data.WALL), first["channel"].isin(data.TOP)], ["노벽 온도", "노정 온도"], "송풍·압력·가스·비율"
    )

    cell_year = flags.drop_duplicates(["time", "channel", "flag"]).groupby(["flag", flags["time"].dt.year]).size()
    by_month = {
        str(m): flag_rate(flags, process[process.index.to_period("M") == m])
        for m in process.index.to_period("M").unique() if m.year >= 2014
    }
    count = table.groupby(["flag", "kind"]).size().unstack(fill_value=0)
    stamp = lambda frame: json.loads(frame.to_json(orient="records", date_format="iso", date_unit="s", force_ascii=False))
    summary = {
        "method": {
            "split": "2013 학습, 2014 보정, 2015~2016-05-18 고정 평가",
            "limit_2014": LIMIT, "budget_per_reason_per_channel": BUDGET,
            "local_window_h": window, "local_window_trial_2014": window_trial,
            "strength_unit": "2013년 16~84백분위 폭의 절반", "event_link": events.LINK,
            "per_cell_per_channel": PER_CELL, "seeds": SEEDS, "reasons": REASONS,
        },
        "rules": stamp(rules.reset_index()),
        "flag_rate": rate,
        "flag_rate_by_channel": {
            str(y): flag_rate(flags, process[years == y], by_channel=True).to_dict() for y in (2014, 2015, 2016)
        },
        "flag_rate_by_month": by_month,
        "flag_cells_by_reason_year": {f: {str(y): int(n) for (_, y), n in g.items()} for f, g in cell_year.groupby(level=0)},
        "basic_counts": {
            "Fb 0 이하 행": int(((flags["flag"] == "physical") & (flags["channel"] == "Fb")).sum()),
            "CO2 음수 행": int(((flags["flag"] == "physical") & (flags["channel"] == "CO2")).sum()),
            "H2 음수 행": int(((flags["flag"] == "physical") & (flags["channel"] == "H2")).sum()),
            "중복 시각": int(process.index.duplicated().sum()), "결측 칸": int(process.isna().sum().sum()),
        },
        "events": {"count": {f: {k: int(v) for k, v in r.items()} for f, r in count.iterrows()}, "over_1500_24h": stamp(long_hot)},
        "relations": relation_overview,
        "injection": {
            "period": [str(period[0]), str(period[1])],
            "by_kind": _with_interval(injected),
            "by_kind_strength_duration": injection_rates(first, ["kind", "strength", "duration_h"]),
            "by_kind_group": injection_rates(first.assign(group=group), ["kind", "group"]),
            "by_kind_year": injection_rates(first.assign(year=first["start"].dt.year.astype(str)), ["kind", "year"]),
            "original_flagged_share_by_duration": {
                str(d): float(g["original_flagged"].mean()) for d, g in first.groupby("duration_h")
            },
        },
    }
    return flags, table, injected, relation, summary


def main():
    flags, table, injected, relation, summary = run(data.load_process())
    flags.to_parquet(data.OUTPUTS / "1_flags.parquet", index=False)
    table.to_parquet(data.OUTPUTS / "1_events.parquet", index=False)
    relation.to_parquet(data.OUTPUTS / "1_relations.parquet", index=False)
    injected.to_csv(data.OUTPUTS / "1_injection.csv", index=False, encoding="utf-8-sig")
    (data.OUTPUTS / "1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")
    print("표시 비율", {k: round(v, 4) for k, v in summary["flag_rate"].items()})
    print(pd.DataFrame(summary["events"]["over_1500_24h"]).to_string())
    print(pd.DataFrame(summary["injection"]["by_kind"]).round(3).to_string())


if __name__ == "__main__":
    main()
