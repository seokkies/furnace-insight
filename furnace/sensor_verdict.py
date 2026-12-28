"""센서 신뢰도 판정표: 시각×채널마다 기록을 그대로 믿고 써도 되는지를 사유와 함께 적는다.

설비 고장을 진단하지 않는다. 이상 표시(1_flags)와 복원표(2_restored)에서 그 시각까지 알 수 있는 것만
쓴다. 사건 표(1_events)의 길이와 끝 시각은 나중에야 정해지므로 event_id 를 잇는 데만 쓴다.

판정의 순서는 RULES 하나에 있고 위에서부터 처음 맞는 것을 쓴다. 쓸 수 없는 값인지를 먼저 묻는다.
온도 14개가 함께 1,500도를 넘은 시각은 "함께 변함"에도 들지만, 주의는 값을 조심해서 쓰라는 뜻이라
값 자체가 믿기 어려운 칸에 줄 수 없다. 짝 채널도 같이 넘어 복원값이 없으므로 판단 보류다.

송풍량 0은 송풍 압력도 0에 가까우면 불가능한 값이 아니라 송풍 정지다. 정지 시각에는 모든 채널이 평소와
다르고 복원 대조도 할 수 없어, 표시가 없는 채널까지 주의로 둔다.

기준은 2013~14년 자료로만 정하고 2015~16년에는 그대로 적용한다.

    python -m furnace.sensor_verdict    # 1_flags, 1_events, 2_restored, 2_restore_summary, 2_regimes 가 먼저 있어야 한다
"""
import json

import numpy as np
import pandas as pd

from furnace import events
from furnace.data import CHANNELS, OUTPUTS, TOP, WALL
from furnace.detect import BUDGET, _cut

USE, CAUTION, CHECK, HOLD = "사용", "주의", "대조 필요", "판단 보류"
RULES = [  # (갈래, 판정)
    ("쓸 수 없는 값, 복원값 없음", HOLD),
    ("쓸 수 없는 값, 복원값 있음", CHECK),
    ("송풍 정지", CAUTION),
    ("표시 있고 복원 추정과 차이 큼", CHECK),
    ("표시 있고 함께 벗어난 채널이 기준 미만", CHECK),
    ("표시 있고 여러 채널이 함께 벗어남", CAUTION),
    ("표시 없음", USE),
]
# 앞에 있는 사유일수록 대표 사유로 쓴다. event_id 도 대표 사유의 사건이다.
FLAGS = {
    "missing": "기록된 값이 없음",
    "duplicate_time": "같은 시각의 기록이 둘 이상임",
    "physical": "물리 범위를 벗어남",
    "over_1500": "온도가 1,500도를 넘음",
    "out_of_range": "2013년 범위를 벗어남",
    "local": "직전 창의 중앙값에서 크게 벗어남",
    "jump": "1시간 변화가 큼",
    "stuck": "같은 값이 오래 이어짐",
}
MOVED = ["physical", "over_1500", "out_of_range", "local", "jump"]  # 멈춘 값과 빈 값은 "함께 변함"으로 세지 않는다
PRESSURE = ["Ph", "Pt", "dPu", "dPl"]  # dP 는 Ph-Pt, dPu+dPl 과 거의 같아 이들과 함께 벗어나면 따로 세지 않는다
CHANCE = 0.05  # 채널들이 서로 무관할 때 우연히 겹칠 시각 / 실제로 겹친 시각의 상한
STOP_SHARE = 0.1  # 송풍 압력이 2013년 중앙값의 이 비율 이하이면 송풍량 0을 정지로 본다. 가정값


def grid(restored, flags):
    """시각 공백까지 채운 시각×채널 표. 없는 시각은 값이 빈 행이 된다. 행은 시각, CHANNELS 순서다."""
    if restored.duplicated(["time", "channel"]).any():
        raise ValueError("복원표에 같은 시각·채널이 두 번 있다")
    hours = pd.date_range(restored["time"].min(), restored["time"].max(), freq="h")
    cells = pd.MultiIndex.from_product([hours, CHANNELS], names=["time", "channel"])
    keys = pd.MultiIndex.from_frame(flags[["time", "channel"]])
    if not keys.isin(cells).all() or not flags["flag"].isin(list(FLAGS)).all():
        raise ValueError("이상 표시에 판정표에 없는 칸이나 모르는 사유가 있다")
    source = pd.MultiIndex.from_frame(restored[["time", "channel"]])
    if not source.isin(cells).all():
        raise ValueError("복원표에 정시가 아닌 시각이나 모르는 채널이 있다")
    t = restored.set_index(["time", "channel"])[["observed", "restored", "tolerance", "offered", "reason"]].reindex(cells)
    t["offered"] = t["offered"].eq(True)
    for f in FLAGS:
        t[f] = cells.isin(keys[(flags["flag"] == f).to_numpy()])
    t["missing"] |= t["observed"].isna()
    return t


def moved_count(moved):
    """시각마다 벗어난 채널 수. moved 는 시각 x CHANNELS 참·거짓 배열이다."""
    at = [CHANNELS.index(c) for c in PRESSURE]
    n = moved.sum(axis=1)
    return n - (moved[:, CHANNELS.index("dP")] & moved[:, at].any(axis=1))


def evidence(t, stop_pressure, compared):
    """판정에 쓰는 시각×채널 근거. compared 는 복원 추정과의 차이를 근거로 삼는 채널이다."""
    wide = lambda s: s.to_numpy().reshape(-1, len(CHANNELS))
    every = lambda hourly: np.repeat(hourly, len(CHANNELS))
    x, channel = wide(t["observed"]), t.index.get_level_values("channel")
    stop = every((x[:, CHANNELS.index("Fb")] == 0) & (x[:, CHANNELS.index("Ph")] <= stop_pressure))
    known = t["restored"].notna().to_numpy() & channel.isin(compared)
    return pd.DataFrame(
        {
            "stop": stop,
            "unusable": t["missing"] | t["duplicate_time"] | t["over_1500"] | (t["physical"] & ~(stop & (channel == "Fb"))),
            "flagged": t[list(FLAGS)].any(axis=1),
            "moved": t[MOVED].any(axis=1),
            "together": every(moved_count(wide(t[MOVED].any(axis=1)))),
            "ratio": ((t["observed"] - t["restored"]).abs() / t["tolerance"]).where(known),
        },
        index=t.index,
    )


def decide(t, e, min_together):
    """칸마다 RULES 의 번호."""
    hits = [
        e["unusable"] & ~t["offered"],
        e["unusable"],
        e["stop"],
        e["flagged"] & (e["ratio"] > 1),
        e["flagged"] & ~(e["moved"] & (e["together"] >= min_together)),
        e["flagged"],
    ]
    return np.select(hits, range(len(hits)), len(RULES) - 1)


def explain(t, e, rule, min_together):
    """칸마다 한국어 한 문장."""
    out = pd.Series("이상 표시가 없고 다른 채널로 낸 추정과의 차이도 허용 폭 안이다.", t.index)
    used = rule == len(RULES) - 1
    out[used & e["ratio"].isna()] = "이상 표시가 없으며 복원 추정과는 대조하지 않았다."
    far = used & (e["ratio"] > 1)
    out[far] = [f"이상 표시가 없어 사용하되 다른 채널로 낸 추정과 허용 폭의 {r:.1f}배 차이가 있다." for r in e.loc[far, "ratio"]]

    rest = np.flatnonzero(~used)
    marks = t[list(FLAGS)].to_numpy()[rest]
    texts = []
    for r, mark, c, n, ratio, stop, why in zip(
        rule[rest], marks, t.index.get_level_values("channel")[rest], e["together"].to_numpy()[rest],
        e["ratio"].to_numpy()[rest], e["stop"].to_numpy()[rest], t["reason"].to_numpy()[rest],
    ):
        said = ", ".join(s for s, m in zip(FLAGS.values(), mark) if m)
        if r == 0:
            why = why if isinstance(why, str) and "정상 기록" not in why else "이 칸에는 복원값을 내지 않음"
            texts.append(f"{said}(같은 시각 이탈 채널 {n}개), 복원값도 없어({why}) 판단을 보류한다.")
        elif r == 1:
            texts.append(f"{said}(같은 시각 이탈 채널 {n}개), 기록 대신 복원값과 대조해야 한다.")
        elif r == 2:
            extra = f" 이 채널의 표시는 다음과 같다: {said}" if mark.any() and c != "Fb" else ""
            texts.append("송풍량과 송풍 압력이 함께 0에 가까운 송풍 정지 시각이라 평소 조업의 값과 다르다" + (f"({extra.strip()})." if extra else "."))
        elif r == 3:
            texts.append(f"{said}, 다른 채널로 낸 추정과도 허용 폭의 {ratio:.1f}배 차이가 나 대조가 필요하다.")
        elif r == 4 and not mark[[list(FLAGS).index(f) for f in MOVED]].any():
            texts.append(f"{said}, 측정이 멈춘 것인지 대조가 필요하다.")
        elif r == 4:
            texts.append(f"{said}, 같은 시각에 벗어난 채널이 {n}개로 기준 {min_together}개보다 적어 대조가 필요하다.")
        else:
            texts.append(f"{said}, 같은 시각에 {n}개 채널이 함께 벗어나 조업 변화일 수 있다.")
    out.iloc[rest] = texts
    return out


def link_events(flags, table):
    """표시 (time, channel, flag) 마다 속한 사건의 event_id. 사건을 만들 때와 같은 묶음을 다시 만들어 잇는다."""
    parts = []
    hour = lambda s: ((s - pd.Timestamp("2000-01-01")) // events.data.HOUR).to_numpy()
    for flag, r in events.runs(flags).groupby("flag"):
        r = r.assign(group=events._components(hour(r["start"]), hour(r["end"])))
        g = r.groupby("group")
        r["first"], r["last"] = g["start"].transform("min"), g["end"].transform("max")
        r["channels"] = r["group"].map(g["channel"].agg(lambda c: ",".join(sorted(set(c), key=CHANNELS.index))))
        parts.append(r)
    r = pd.concat(parts, ignore_index=True).merge(
        table[["event_id", "flag", "start", "end", "channels"]].rename(columns={"start": "first", "end": "last"}),
        on=["flag", "first", "last", "channels"], how="left", validate="many_to_one",
    )
    if r["event_id"].isna().any():
        raise ValueError("이상 표시와 사건 표가 맞지 않는다")
    r["time"] = [pd.date_range(a, b, freq="h") for a, b in zip(r["start"], r["end"])]
    r = r.explode("time")
    return r.assign(time=pd.to_datetime(r["time"]))[["time", "channel", "flag", "event_id"]]


def judge(restored, flags, table, rules):
    """판정표와 칸별 RULES 번호. rules 는 calibrate 의 min_together, stop_pressure, compared 를 담는다."""
    t = grid(restored, flags)
    e = evidence(t, rules["stop_pressure"], rules["compared"])
    rule = decide(t, e, rules["min_together"])
    marks = t[list(FLAGS)].to_numpy()
    names = np.array(list(FLAGS))
    out = pd.DataFrame(
        {
            "verdict": np.array([v for _, v in RULES])[rule],
            "reason": explain(t, e, rule, rules["min_together"]),
            "observed": t["observed"], "restored": t["restored"].where(t["offered"]), "tolerance": t["tolerance"], "flags": "",
        }
    )
    hit = np.flatnonzero(marks.any(axis=1))
    out.iloc[hit, out.columns.get_loc("flags")] = [",".join(names[m]) for m in marks[hit]]
    first = link_events(flags, table)
    first = first.assign(order=first["flag"].map(list(FLAGS).index)).sort_values("order").drop_duplicates(["time", "channel"])
    out["event_id"] = first.set_index(["time", "channel"])["event_id"].reindex(out.index)
    return out.reset_index(), rule, e


# ---- 기준: 2013~14년

def chance_overlap(moved, n_shift=500, seed=42):
    """벗어난 채널이 k개 이상인 시각의 수: 관측, 그리고 채널마다 시간축을 따로 돌려 섞었을 때의 기대."""
    rng = np.random.default_rng(seed)
    at_least = lambda n: np.array([(n >= k).sum() for k in range(2, 7)], float)
    null = np.mean(
        [at_least(moved_count(np.column_stack([np.roll(c, rng.integers(len(c))) for c in moved.T]))) for _ in range(n_shift)], axis=0
    )
    seen = at_least(moved_count(moved))
    return {k: {"observed": int(o), "by_chance": float(b), "share": float(b / o) if o else None} for k, o, b in zip(range(2, 7), seen, null)}


def run_hours(over):
    """참이 이어진 시간(현재 시각 포함)."""
    n = np.arange(1, len(over) + 1)
    return n - np.maximum.accumulate(np.where(over, 0, n))


def persistence_transfer(e, compared):
    """표시 없이 복원 차이가 이어진 시간만으로 판정하는 규칙이 다음 기간에도 유지되는지 본다.

    채널마다 앞 기간에서 몫(BUDGET)에 맞춘 지속 시간을 뒤 기간에 적용했을 때 걸리는 칸의 비율이다.
    """
    over = (e["ratio"] > 1).unstack("channel")[compared]
    run = pd.DataFrame({c: run_hours(over[c].to_numpy()) for c in compared}, over.index)
    y, late = run.index.year, run.index.month > 6
    periods = {"2013->2014": (y == 2013, y == 2014), "2013~2014 상반기->2014 하반기": ((y == 2013) | ((y == 2014) & ~late), (y == 2014) & late)}
    return {
        name: float(np.mean([(run.loc[b, c] > _cut(run.loc[a, c].to_numpy(float), BUDGET)).mean() for c in compared]))
        for name, (a, b) in periods.items()
    }


def regime_check(e, regimes):
    """2014년 온도 채널에만 표시가 붙은 시각과 표시가 없는 시각의 조업 상태 변화 비율."""
    state = regimes.set_index("time")["state"].astype(float)
    known = state.notna() & state.shift(1).notna()
    changed = state.ne(state.shift(1))
    flagged = e["flagged"].unstack("channel")
    temp, other = flagged[TOP + WALL].any(axis=1), flagged.drop(columns=TOP + WALL).any(axis=1)
    out = {}
    for name, hit in {"온도만 표시": temp & ~other, "표시 없음": ~temp & ~other, "세 채널 이상 이탈": e["together"].groupby("time").first() >= 3}.items():
        at = hit.index[hit & (hit.index.year == 2014)]
        k = known.reindex(at, fill_value=False)
        out[name] = {"hours": len(at), "unassigned_share": float(1 - k.mean()), "changed_share": float(changed.reindex(at)[k].mean())}
    return out


def calibrate(restored, flags, offered_hours):
    """2013~14년 자료만 잘라 기준을 정한다. offered_hours 는 채널별 복원 제공 길이(2014년에 정한 것)다."""
    t = grid(restored[restored["time"].dt.year <= 2014], flags[flags["time"].dt.year <= 2014])
    compared = [c for c in CHANNELS if offered_hours[c] and c != "dP"]
    ph = t["observed"].xs("Ph", level="channel")
    stop_pressure = float(STOP_SHARE * ph[ph.index.year == 2013].median())
    e = evidence(t, stop_pressure, compared)
    moved = e["moved"].unstack("channel")[CHANNELS]
    going = ~e["stop"].groupby("time").first()
    overlap = {str(y): chance_overlap(moved[going & (moved.index.year == y)].to_numpy()) for y in (2013, 2014)}
    min_together = min(k for k in range(2, 7) if all(v[k]["share"] is not None and v[k]["share"] <= CHANCE for v in overlap.values()))
    many = (e["together"] >= min_together) & e["ratio"].notna() & ~e["stop"] & ~e["unusable"]
    year = e.index.get_level_values("time").year == 2014
    basis = {
        "overlap": overlap,
        "excess_share_2014_together": {
            "flagged": float((e["ratio"] > 1)[many & e["flagged"] & year].mean()),
            "unflagged": float((e["ratio"] > 1)[many & ~e["flagged"] & year].mean()),
        },
        "persistence_transfer": persistence_transfer(e, compared),
    }
    return {"min_together": min_together, "stop_pressure": stop_pressure, "compared": compared}, basis, e


# ---- 요약

def shares(verdict, by):
    n = pd.crosstab(by, verdict).reindex(columns=[USE, CAUTION, CHECK, HOLD], fill_value=0)
    return {str(k): {"cells": int(r.sum()), "count": {v: int(x) for v, x in r.items()}, "share": {v: float(x / r.sum()) for v, x in r.items()}}
            for k, r in n.iterrows()}


def summarize(out, rule, e, table, rules, basis, regime):
    year = out["time"].dt.year
    ratio = e["ratio"].to_numpy()
    quiet = (out["verdict"] == USE) & (ratio > 1)
    known = (out["verdict"] == USE) & ~np.isnan(ratio)
    long_hot = table[(table["flag"] == "over_1500") & (table["hours"] >= 24)]
    cases = {}
    for v in long_hot.itertuples():
        inside = out["time"].between(v.full_start, v.full_end)
        own = out["channel"].isin(v.channels.split(","))
        cases[v.event_id] = {
            "channels": v.channels, "start": str(v.full_start), "end": str(v.full_end), "hours": v.full_hours,
            "count": {k: int(n) for k, n in out.loc[inside & own, "verdict"].value_counts().items()},
            "other_channels_count": {k: int(n) for k, n in out.loc[inside & ~own, "verdict"].value_counts().items()},
        }
    by_rule = pd.crosstab(rule, year).reindex(range(len(RULES)), fill_value=0)
    return {
        "rules": {
            "order": [{"rule": r, "verdict": v} for r, v in RULES],
            "calibration": "2013~2014년 자료로 정하고 2015~2016년에는 그대로 적용",
            "min_together": {"value": rules["min_together"], "criterion": f"2013년과 2014년 모두 우연 겹침 비율이 {CHANCE} 이하인 가장 작은 채널 수",
                             "basis": basis["overlap"], "note": "송풍 정지 시각 제외. 채널마다 시간축을 따로 500번 돌려 섞은 평균과 비교. dP 는 Ph, Pt, dPu, dPl 과 함께 벗어나면 세지 않음"},
            "stop": {"pressure_max": rules["stop_pressure"], "criterion": f"Fb = 0 이고 Ph 가 2013년 중앙값의 {STOP_SHARE}배 이하(가정값)"},
            "unusable": "값 없음, 중복 시각, CO2·H2·Th 음수, 노정·노벽 온도 -30도 미만, 정지가 아닌 송풍량 0 이하, 온도 1,500도 초과(임시 경계)",
            "compared_channels": rules["compared"],
            "restore_difference": {
                "use": "이상 표시가 있는 칸에서만 쓴다. 허용 폭은 2014년 정상 시각 잔차의 99백분위",
                "excess_share_2014_together": basis["excess_share_2014_together"],
                "alone_rejected": f"지속 시간을 앞 기간에서 칸의 {BUDGET}에 맞춰도 다음 기간에는 아래 비율로 늘어 단독 근거로 쓰지 않음",
                "persistence_transfer": basis["persistence_transfer"],
            },
            "regimes": {
                "used": False, "basis_2014": regime,
                "reason": "군집 입력이 송풍·압력·가스 채널 자신이라 한 채널의 오류가 상태 변화를 만들 수 있고, 표시가 몰린 시각은 배정이 자주 비며, 온도만 표시된 시각도 대부분 상태가 바뀌지 않는다",
            },
            "relations": "사건이 끝난 뒤 구간 전체로 계산한 값이라 판정에 쓰지 않음",
        },
        "by_year": shares(out["verdict"], year),
        "by_channel_year": {str(y): shares(out["verdict"][year == y], out["channel"][year == y]) for y in (2013, 2014, 2015, 2016)},
        "by_rule_year": {RULES[r][0]: {str(y): int(n) for y, n in row.items()} for r, row in by_rule.iterrows()},
        "events_over_1500_24h": cases,
        "use_but_restore_differs": {
            "note": "사용으로 둔 칸 가운데 복원 추정과의 차이가 허용 폭을 넘는 비율. 분모는 대조할 수 있는 사용 칸",
            "by_year": {str(y): float(g.mean()) for y, g in quiet[known].groupby(year[known])},
            "by_channel_year": {str(y): {c: float(v) for c, v in g.groupby(out.loc[g.index, "channel"]).mean().items()} for y, g in quiet[known].groupby(year[known])},
        },
    }


def main():
    read = lambda name: pd.read_parquet(OUTPUTS / f"{name}.parquet")
    restored, flags, table = read("2_restored"), read("1_flags"), read("1_events")
    by_channel = json.loads((OUTPUTS / "2_restore_summary.json").read_text("utf-8"))["채널별"]
    rules, basis, past = calibrate(restored, flags, {c: by_channel[c]["offered_hours"] for c in CHANNELS})
    out, rule, e = judge(restored, flags, table, rules)
    summary = summarize(out, rule, e, table, rules, basis, regime_check(past, read("2_regimes")))
    out.to_parquet(OUTPUTS / "2_sensor_verdict.parquet", index=False)
    (OUTPUTS / "2_sensor_verdict_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")
    print(json.dumps({k: summary[k] for k in ("rules", "by_year", "by_rule_year", "events_over_1500_24h")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
