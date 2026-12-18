"""점검 사유를 사건으로 묶고, 사건 구간의 채널 관계를 2013년과 비교한다."""
import numpy as np
import pandas as pd

from furnace import data

LINK = 0.5  # 두 채널의 이탈 구간이 시간으로 이만큼(교집합/합집합) 겹치면 같은 사건으로 본다
ANY = "any"  # 사유를 가리지 않고 묶은 사건


def runs(flags):
    """같은 사유·채널에서 1시간 간격으로 이어지는 표시를 구간으로 만든다. flags: time, channel, flag."""
    f = flags[["flag", "channel", "time"]].drop_duplicates().sort_values(["flag", "channel", "time"])
    new = f[["flag", "channel"]].ne(f[["flag", "channel"]].shift()).any(axis=1) | f["time"].diff().ne(data.HOUR)
    return (
        f.groupby(new.cumsum().to_numpy())
        .agg(flag=("flag", "first"), channel=("channel", "first"), start=("time", "min"), end=("time", "max"))
        .reset_index(drop=True)
    )


def _components(start, end):
    """시간 겹침이 LINK 이상인 구간끼리 이은 연결 성분 번호. start, end 는 시간 단위 정수이고 end 를 포함한다."""
    order = np.argsort(start, kind="stable")
    root = np.arange(len(start))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    active = []
    for i in order:
        active = [j for j in active if end[j] >= start[i]]
        for j in active:
            shared = min(end[i], end[j]) - start[i] + 1
            total = max(end[i], end[j]) - start[j] + 1
            if shared / total >= LINK:
                root[find(i)] = find(j)
        active.append(i)
    return np.array([find(i) for i in range(len(start))], dtype=int)


def group_events(flags):
    """사건 표. 사유별로 묶고, 사유를 가리지 않은 묶음(flag = any)을 덧붙인다. 두 묶음의 건수를 더하지 않는다.

    hours 는 사건의 처음부터 끝까지, full_* 는 사건의 모든 채널이 함께 표시된 시각의 처음·끝·시간 수다.
    single_hours / multi_hours 는 그 사유가 한 채널에만 / 두 채널 이상에 붙은 시간이다(사건 밖 채널 포함).
    """
    flags = pd.concat([flags[["time", "channel", "flag"]], flags[["time", "channel"]].assign(flag=ANY)])
    flags = flags.drop_duplicates()
    order = {c: i for i, c in enumerate(data.CHANNELS)}
    rows = []
    for flag, r in runs(flags).groupby("flag"):
        per_hour = flags[flags["flag"] == flag].groupby("time").size()
        hour = lambda s: ((s - pd.Timestamp("2000-01-01")) // data.HOUR).to_numpy()
        for _, g in r.groupby(_components(hour(r["start"]), hour(r["end"]))):
            channels = sorted(set(g["channel"]), key=order.get)
            times = pd.concat([pd.Series(pd.date_range(a, b, freq="h")) for a, b in zip(g["start"], g["end"])])
            count = times.value_counts().sort_index()
            full = count.index[count == len(channels)]
            others = per_hour.reindex(count.index)
            rows.append(
                {
                    "flag": flag,
                    "kind": "단독" if len(channels) == 1 else "동시",
                    "start": count.index[0],
                    "end": count.index[-1],
                    "hours": len(count),
                    "n_channels": len(channels),
                    "channels": ",".join(channels),
                    "full_start": full[0] if len(full) else pd.NaT,
                    "full_end": full[-1] if len(full) else pd.NaT,
                    "full_hours": len(full),
                    "single_hours": int((others == 1).sum()),
                    "multi_hours": int((others > 1).sum()),
                }
            )
    out = pd.DataFrame(rows).sort_values(["flag", "start", "channels"], ignore_index=True)
    out.insert(0, "event_id", out["flag"] + "_" + (out.groupby("flag").cumcount() + 1).astype(str).str.zfill(4))
    return out


def spearman(frame):
    """채널 쌍의 순위상관 행렬. 구간 안에서 값이 변하지 않은 채널은 NaN 이다."""
    ranks = frame.rank().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.corrcoef(ranks, rowvar=False)


def _windows(process, hours, n, rng):
    starts = rng.integers(0, len(process) - hours + 1, n)
    i, j = np.triu_indices(process.shape[1], 1)
    return np.stack([spearman(process.iloc[s : s + hours])[i, j] for s in starts])


def _outside(rho, lo, hi):
    """띠를 벗어난 쌍의 비율. 계산되지 않은 쌍은 분모에서 뺀다."""
    ok = ~np.isnan(rho) & ~np.isnan(lo)
    return ((rho < lo) | (rho > hi))[ok].mean()


def relations(process, events, flags, n_windows=200, seed=42):
    """사건 구간의 Spearman 과 2013년 같은 길이 창의 95% 범위.

    짧은 창의 상관은 원래 크게 흔들린다. 2013년 전체 값(rho_2013)과의 차이만 보지 않고 길이를 맞춘
    창의 범위(lo, hi)와 견준다. 해가 바뀐 영향을 가르려고 같은 해에서 1,500도 초과가 없는 창도 본다.
    """
    base = process[process.index.year == 2013]
    i, j = np.triu_indices(process.shape[1], 1)
    names = np.array(process.columns)
    year_rho = spearman(base)[i, j]
    hot = process.index.isin(flags.loc[flags["flag"] == "over_1500", "time"])
    tables, overview = [], []
    for e in events.itertuples():
        window = process.loc[e.start : e.end]
        rng = np.random.default_rng(seed)
        normal = _windows(base, len(window), n_windows, rng)
        with np.errstate(all="ignore"):
            lo, hi = np.nanquantile(normal, [0.025, 0.975], axis=0)
        rho = spearman(window)[i, j]
        tables.append(
            pd.DataFrame(
                {
                    "event_id": e.event_id, "start": e.start, "end": e.end, "hours": len(window),
                    "channel_a": names[i], "channel_b": names[j], "rho": rho, "rho_2013": year_rho,
                    "window_median_2013": np.nanmedian(normal, axis=0), "lo": lo, "hi": hi,
                    "outside": np.where(np.isnan(rho), None, (rho < lo) | (rho > hi)),
                }
            )
        )
        own = np.array([_outside(r, lo, hi) for r in normal])
        in_year = (process.index.year == e.start.year)
        pool, cold = process[in_year], ~hot[in_year]
        calm = np.flatnonzero(np.convolve(cold, np.ones(len(window)), "valid") == len(window))
        picks = rng.choice(calm, n_windows)
        same_year = [_outside(spearman(pool.iloc[s : s + len(window)])[i, j], lo, hi) for s in picks]
        overview.append(
            {
                "event_id": e.event_id, "channels": e.channels, "start": str(e.start), "hours": len(window),
                "pairs": int((~np.isnan(rho)).sum()),
                "outside_share": float(_outside(rho, lo, hi)),
                "outside_share_2013_median": float(np.median(own)),
                "outside_share_2013_p95": float(np.quantile(own, 0.95)),
                "outside_share_same_year_median": float(np.median(same_year)),
                "outside_share_same_year_p95": float(np.quantile(same_year, 0.95)),
                "band_width_2013_median": float(np.nanmedian(hi - lo)),
            }
        )
    return pd.concat(tables, ignore_index=True), overview
