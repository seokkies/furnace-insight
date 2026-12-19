"""시차별 Spearman 순위상관: 센서-Si, 센서-센서. 연도별로 나누고 7일 블록 재표집 구간을 붙인다.

일곱 시차를 같은 표본에서 비교한다. 시차가 긴 쪽의 상관이 크다는 것은 먼저 움직였다는 뜻일 뿐
원인이라는 뜻이 아니고, 자기상관이 큰 채널은 이웃한 시차의 값이 거의 같다.

    python -m furnace.lags
"""
import json

import numpy as np
import pandas as pd

from furnace.data import CHANNELS, OUTPUTS, load_process, load_samples
from furnace.restore import normal_rows

LAGS = (1, 2, 3, 4, 6, 8, 12)
N_BOOT = 1000


def lagged(process, times, lag):
    """times 에서 lag 시간을 뺀 시각 이전의 가장 가까운 정시 값."""
    return process[CHANNELS].reindex((pd.DatetimeIndex(times) - pd.Timedelta(hours=lag)).floor("h")).to_numpy()


def common(process, times, extra=()):
    """모든 시차의 공정 행이 정상인 times. extra 에 0 을 넣으면 목표 시각의 공정 행도 본다."""
    ok = normal_rows(process)
    t = pd.DatetimeIndex(times)
    keep = np.ones(len(t), bool)
    for lag in (*extra, *LAGS):
        keep &= ok.reindex((t - pd.Timedelta(hours=lag)).floor("h"), fill_value=False).to_numpy()
    return keep


def spearman_blocks(x, y, times, n_boot=N_BOOT, seed=42, days=7):
    """x 의 모든 열과 y 의 모든 열의 순위상관과 95% 구간.

    순위는 전체 표본에서 한 번 매기고, 블록을 다시 뽑을 때 순위를 새로 매기지 않는다.
    """
    rx = pd.DataFrame(x).rank().to_numpy()
    ry = pd.DataFrame(y).rank().to_numpy()
    rx, ry = (rx - rx.mean(0)) / len(rx), (ry - ry.mean(0)) / len(ry)
    _, block = np.unique((pd.DatetimeIndex(times) - pd.Timestamp("2013-01-01")).days // days, return_inverse=True)
    m = np.zeros((block.max() + 1, len(rx)))
    m[block, np.arange(len(rx))] = 1
    sums = [m @ a for a in (rx, rx**2, ry, ry**2)]
    cross = np.stack([(m * ry[:, j]) @ rx for j in range(ry.shape[1])], axis=2)  # 블록, x열, y열
    count = m.sum(1)

    def corr(w):  # w: 재표집, 블록
        n = (w @ count)[:, None]
        sx, sxx, sy, syy = (w @ s for s in sums)
        sxy = np.tensordot(w, cross, 1)
        cov = sxy - sx[:, :, None] * sy[:, None, :] / n[:, :, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            return cov / np.sqrt((sxx - sx**2 / n)[:, :, None] * (syy - sy**2 / n)[:, None, :])

    pick = np.random.default_rng(seed).multinomial(len(count), np.full(len(count), 1 / len(count)), n_boot)
    boot = np.concatenate([corr(w.astype(float)) for w in np.array_split(pick, 10)])
    lo, hi = np.nanquantile(boot, [0.025, 0.975], axis=0)
    return corr(np.ones((1, len(count))))[0], lo, hi, len(count)


def rows(process, times, y, names, **key):
    out = []
    for lag in LAGS:
        rho, lo, hi, blocks = spearman_blocks(lagged(process, times, lag), y, times)
        i, j = np.indices(rho.shape).reshape(2, -1)
        out.append(pd.DataFrame({**key, "lag": lag, "source": np.array(CHANNELS)[i], "target": np.array(names)[j],
                                 "n": len(y), "blocks": blocks, "rho": rho.ravel(), "lo": lo.ravel(), "hi": hi.ravel()}))
    return pd.concat(out, ignore_index=True)


def build(process, samples):
    """kind 는 sensor-si / sensor-sensor, load 는 전체 또는 송풍량 구간(1시간 전 값, 2013년 3분위)."""
    parts = []
    s = samples[common(process, samples["sample_time"])]
    fb = lagged(process, s["sample_time"], 1)[:, CHANNELS.index("Fb")]
    cut = np.quantile(fb[s["sample_time"].dt.year == 2013], [1 / 3, 2 / 3])
    load = np.array(["송풍 하", "송풍 중", "송풍 상"])[np.digitize(fb, cut)]
    hours = process.index[common(process, process.index, extra=(0,))]
    for year in (2013, 2014, 2015, 2016):
        now = (s["sample_time"].dt.year == year).to_numpy()
        for name in ("전체", "송풍 하", "송풍 중", "송풍 상"):
            g = s[now & ((load == name) | (name == "전체"))]
            parts.append(rows(process, g["sample_time"], g[["si"]].to_numpy(), ["Si"], kind="sensor-si", year=year, load=name))
        t = hours[hours.year == year]
        parts.append(rows(process, t, process.loc[t, CHANNELS].to_numpy(), CHANNELS, kind="sensor-sensor", year=year, load="전체"))
    d = pd.concat(parts, ignore_index=True)
    return d[d["source"] != d["target"]].reset_index(drop=True), cut


def summarize(d, cut):
    si = d[(d["kind"] == "sensor-si") & (d["load"] == "전체")]
    sign = si.groupby("source")["rho"].agg(lambda r: int(np.sign(r).sum()))
    clear = si.assign(c=(si["lo"] > 0) | (si["hi"] < 0)).groupby("source")["c"].all()
    span = si.groupby(["source", "year"])["rho"].agg(lambda r: r.max() - r.min()).unstack()
    ss = d[d["kind"] == "sensor-sensor"]
    both = ss.merge(ss, left_on=["year", "lag", "source", "target"], right_on=["year", "lag", "target", "source"], suffixes=("", "_back"))
    both["lead"] = both["rho"].abs() - both["rho_back"].abs()
    m = both[both["lag"] == 1].pivot_table(index=["source", "target"], columns="year", values="lead")
    top = m[(m > 0).all(axis=1)].min(axis=1).sort_values(ascending=False).head(10)
    return {
        "표본(공통)": {k: {str(y): int(n) for y, n in g.groupby("year")["n"].max().items()} for k, g in d[d["load"] == "전체"].groupby("kind")},
        "송풍량-Si": {str(y): {str(r.lag): [round(r.rho, 4), round(r.lo, 4), round(r.hi, 4)] for r in g.itertuples()}
                    for y, g in si[si["source"] == "Fb"].groupby("year")},
        "송풍량 구간 경계": [float(v) for v in cut],
        "송풍량-Si 송풍 구간별(시차 3시간)": {f"{r.year}/{r.load}": [r.n, round(r.rho, 3), round(r.lo, 3), round(r.hi, 3)] for r in
                                  d[(d["kind"] == "sensor-si") & (d["load"] != "전체") & (d["source"] == "Fb") & (d["lag"] == 3)].itertuples()},
        "네 해 일곱 시차 부호가 모두 같은 채널": sorted(sign[sign.abs() == 4 * len(LAGS)].index, key=CHANNELS.index),
        "그중 구간이 모두 0을 벗어난 채널": sorted(clear[clear].index, key=CHANNELS.index),
        "Si 상관의 시차 간 폭(연도별 채널 중앙값)": {str(y): float(v) for y, v in span.median().items()},
        "네 해 모두 1시간 앞선 쪽 상관이 더 큰 채널 쌍(차이 최솟값 상위 10)": {f"{a}->{b}": round(float(v), 4) for (a, b), v in top.items()},
    }


def main():
    process = load_process()
    d, cut = build(process, load_samples())
    d.to_parquet(OUTPUTS / "2_lags.parquet", index=False)
    out = summarize(d, cut)
    (OUTPUTS / "2_lags_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
