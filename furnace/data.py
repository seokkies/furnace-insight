"""원본 읽기, 캐시, 행 조건, 시료 키. 원본 파일은 고치지 않는다."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"

RAW, TABLE, DICTIONARY = "01_고로_원본.xlsx", "02_Si_모델용_16507건.csv", "03_모델용_변수사전.csv"
# 이 저장소의 숫자를 만든 파일의 SHA-256
SHA256 = {
    RAW: "c526e76f621a91131b102a6cabedc8a74950607fb93eeadddbf4c2a81a8d0142",
    TABLE: "9e38ccbfdca81acfac2d9b610e823d610242e8cb592a323fe0adb122d16a9557",
    DICTIONARY: "4605d3bf176d0d2a54642b19f76702abc8c69c2a26c5ee7c3e19e712f4237933",
}

FLOW = ["Fb", "Ph", "Pc", "Fo", "Th", "Tc", "dP", "dPu", "dPl", "Pt", "CO2", "H2"]
TOP = [f"Tt{i}" for i in range(1, 5)]
WALL = [f"Tp{i}" for i in range(1, 11)]
SENSORS = FLOW + TOP + WALL  # 26개
CHANNELS = SENSORS + ["R"]  # 광석·코크스 비율을 더한 27열

HOUR = pd.Timedelta("1h")


def data_dir():
    path = os.environ.get("FURNACE_DATA")
    if not path:
        raise RuntimeError("환경변수 FURNACE_DATA 에 원본 폴더 경로를 넣어야 한다")
    if not (Path(path) / RAW).exists():
        raise FileNotFoundError(f"{path} 에 {RAW} 이 없다")
    return Path(path)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_hashes():
    return {name: sha256(data_dir() / name) for name in SHA256}


def sample_id(sample_time):
    """시료 키. 원본에 시료 ID가 없어 분 단위 기록 시각으로 만든다(예: S201301010440)."""
    t = pd.Series(pd.to_datetime(sample_time)).reset_index(drop=True)
    if t.isna().any() or (t != t.dt.floor("min")).any():
        raise ValueError("시료 시각이 비었거나 분보다 잘게 기록됐다")
    key = "S" + t.dt.strftime("%Y%m%d%H%M")
    if key.duplicated().any():
        raise ValueError("시료 시각이 겹쳐 시료 키를 만들 수 없다")
    return key


def _read_sources():
    book = pd.read_excel(data_dir() / RAW, sheet_name=["data", "Si"])
    process = book["data"].rename(columns={"dt": "time"})
    process["time"] = pd.to_datetime(process["time"])
    process = process[["time"] + CHANNELS].sort_values("time", ignore_index=True)
    if not process["time"].diff().iloc[1:].eq(HOUR).all():
        raise ValueError("공정 시각 간격이 1시간이 아닌 곳이 있다")

    si = book["Si"].rename(columns={"dt": "sample_time", "Si": "si"})
    si["sample_time"] = pd.to_datetime(si["sample_time"])
    si = si.sort_values("sample_time", ignore_index=True)
    si.insert(0, "sample_id", sample_id(si["sample_time"]))

    # 기본 파서는 마지막 자리가 달라지고, 부스팅 분기가 그 차이에 반응한다. round_trip 으로 원값을 읽는다.
    table = pd.read_csv(
        data_dir() / TABLE, parse_dates=["sample_time", "process_cutoff"], float_precision="round_trip"
    ).sort_values("sample_time", ignore_index=True)
    table = pd.concat([sample_id(table["sample_time"]).rename("sample_id"), table], axis=1)
    return {"process": process, "si": si, "model_table": table}


def load(name):
    """name: process(29,602행) / si(16,589건) / model_table(16,507건, 입력 230열).

    원본이나 이 파일의 해시가 캐시를 만들 때와 다르면 캐시를 다시 만든다.
    """
    key = source_hashes() | {"data.py": sha256(__file__)}
    stamp = OUTPUTS / "0_cache_key.json"
    if not stamp.exists() or json.loads(stamp.read_text("utf-8")) != key:
        OUTPUTS.mkdir(exist_ok=True)
        stamp.unlink(missing_ok=True)
        for k, df in _read_sources().items():
            df.to_parquet(OUTPUTS / f"0_{k}.parquet", index=False)
        stamp.write_text(json.dumps(key, ensure_ascii=False, indent=2), "utf-8")
    return pd.read_parquet(OUTPUTS / f"0_{name}.parquet")


def load_process():
    """시각을 색인으로 둔 공정 27열."""
    return load("process").set_index("time")


def process_checks(process):
    """기본 점검(송풍량 0 이하, CO2·H2 음수, 온도 3311.20)의 조건별 참·거짓 표. 시료 직전 4행에 참이 하나라도 있으면 그 시료를 분석에서 뺀다."""
    return pd.DataFrame(
        {
            "송풍량 0 이하": process["Fb"] <= 0,
            "CO2 음수": process["CO2"] < 0,
            "H2 음수": process["H2"] < 0,
            "온도 3311.20 일치": (process[TOP + WALL] == 3311.2).any(axis=1),
        }
    )


def process_cutoff(sample_time):
    """시료 시각에서 1시간을 뺀 뒤 정시로 내린 시각. 1시간은 가정이다."""
    return (pd.to_datetime(sample_time) - HOUR).dt.floor("h")


def label_si(si, process):
    """Si 전 건에 process_cutoff, 제외 사유, 이전 Si 조건을 붙인다.

    창은 process_cutoff 에서 끝나는 공정 4행이다. 사유가 여럿이면 exclusion 에 모두 적는다.
    prior_si_ok: 2~6시간 전(양 끝 포함)의 가장 최근 기록이 양수인 시료. 최근 기록이 0이면
    그 앞의 양수로 넘어가지 않는다. ridge27 의 학습 표본 조건이다.
    """
    out = si.copy()
    out["process_cutoff"] = process_cutoff(out["sample_time"])
    checks = process_checks(process)
    window = checks.astype(float).rolling(4, min_periods=4).max().reindex(out["process_cutoff"])
    reasons = pd.DataFrame({"Si 0 이하": (out["si"] <= 0).to_numpy()})
    reasons["공정 4행 없음"] = window.isna().any(axis=1).to_numpy()
    for col in checks:
        reasons[col] = window[col].eq(1).to_numpy()
    out["exclusion"] = [", ".join(reasons.columns[row]) for row in reasons.to_numpy()]

    t = out["sample_time"].to_numpy()
    last = np.searchsorted(t, t - np.timedelta64(2, "h"), side="right") - 1
    prior_time, prior_si = t[last.clip(0)], out["si"].to_numpy()[last.clip(0)]
    out["prior_si_ok"] = (last >= 0) & (prior_time >= t - np.timedelta64(6, "h")) & (prior_si > 0)
    return out


def split_of(sample_time):
    year = sample_time.dt.year
    return np.select([year == 2013, year == 2014], ["train", "validation"], "test")


def load_samples():
    """분석 대상 16,507건: sample_id, sample_time, process_cutoff, split, si, prior_si_ok."""
    d = label_si(load("si"), load_process())
    d = d[d["exclusion"] == ""].reset_index(drop=True)
    d["split"] = split_of(d["sample_time"])
    return d[["sample_id", "sample_time", "process_cutoff", "split", "si", "prior_si_ok"]]


def exclusion_counts(labeled):
    """제외 건수. 공정 조건은 한 시료에 겹칠 수 있어 사유별 합이 제외 합계보다 클 수 있다."""
    zero = labeled["si"] <= 0
    bad = labeled["exclusion"] != ""
    reasons = labeled.loc[bad & ~zero, "exclusion"].str.split(", ").explode()
    return {
        "Si 기록": len(labeled),
        "Si 0 이하": int(zero.sum()),
        "양수 Si": int((~zero).sum()),
        "양수 중 공정 조건 미충족": int((bad & ~zero).sum()),
        "미충족 사유별(중복 허용)": {k: int(v) for k, v in reasons.value_counts().items()},
        "분석 대상": int((~bad).sum()),
        "이전 Si 조건도 충족": int((~bad & labeled["prior_si_ok"]).sum()),
    }
