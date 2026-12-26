import json

import numpy as np
import pandas as pd
import pytest

from furnace import si_eval, si_verdict as sv
from furnace.data import CHANNELS, OUTPUTS

T = pd.date_range("2015-01-01", periods=240, freq="h")
CUT = T[200]
WIDTHS = {"hgb": (-0.1, 0.2), "ridge27": (-0.3, 0.4)}
LIMITS = {"model_gap": 0.125, "n_out_of_range": 5}
COLUMNS = ["sample_id", "sample_time", "process_cutoff", "model", "train_years", "estimate", "low90", "high90", "verdict"]
COLUMNS += ["hold_rules", "hold_channels", "review_channels", "reason"]
needs_outputs = pytest.mark.skipif(not (OUTPUTS / "3_si_verdict.parquet").exists(), reason="3_si_verdict.parquet 이 없다")


def sensor(*marks):
    """모두 사용인 판정표에 (cutoff 에서 거슬러 간 시간, 채널, 판정)을 넣고 행 순서를 섞는다."""
    s = pd.DataFrame([(t, c) for t in T for c in CHANNELS], columns=["time", "channel"]).assign(verdict="사용", reason="이상 없음.")
    for back, channel, verdict in marks:
        at = (s["time"] == CUT - pd.Timedelta(hours=back)) & (s["channel"] == channel)
        s.loc[at, ["verdict", "reason"]] = [verdict, f"{channel} {back}시간 전 사유."]
    return s.sample(frac=1, random_state=0)


def samples(*estimates, cutoffs=None):
    r = pd.DataFrame(estimates, columns=["hgb", "ridge27"])
    r["process_cutoff"] = cutoffs if cutoffs is not None else CUT
    r["sample_time"] = r["process_cutoff"] + pd.Timedelta("70min")
    r["sample_id"] = [f"S{i}" for i in range(len(r))]
    return r.assign(train_years="2013-2014", model_gap=(r["hgb"] - r["ridge27"]).abs(), n_out_of_range=0, n_hot=0)


def run(estimates, *marks):
    return sv.judge(samples(*estimates), sensor(*marks), WIDTHS, LIMITS).set_index(["sample_id", "model"])


def test_clean_sample_is_shown_with_interval():
    out = run([(0.5, 0.375)])  # 차이가 기준과 같으면 넘은 것이 아니다
    assert (out["verdict"] == "표시").all()
    assert (out[["hold_rules", "hold_channels", "review_channels"]] == "").all(axis=None)
    assert out["low90"].tolist() == pytest.approx([0.4, 0.075])
    assert out["high90"].tolist() == pytest.approx([0.7, 0.775])
    assert out["reason"].str.contains("모두 사용 판정").all()


def test_negative_estimate_holds_only_its_model():
    out = run([(0.05, -0.05), (0.0, 0.1)])
    assert out["hold_rules"].to_dict() == {("S0", "hgb"): "", ("S0", "ridge27"): "추정 음수", ("S1", "hgb"): "", ("S1", "ridge27"): ""}
    assert "-0.0500%" in out.loc[("S0", "ridge27"), "reason"]


def test_model_gap_holds_both_models():
    out = run([(0.5, 0.37)])
    assert (out["hold_rules"] == "모델 차이").all() and (out["verdict"] == "보류").all()


def test_missing_estimate_holds_both_models():
    """한쪽 추정이 비면 두 모델의 차이를 확인할 수 없다."""
    out = run([(0.5, np.nan)])
    assert (out["hold_rules"] == "모델 차이").all() and (out["verdict"] == "보류").all()
    assert out["reason"].str.contains("빈 추정이 있어").all() and not out["reason"].str.contains("nan").any()


def test_held_channel_holds_both_models_and_quotes_the_latest_cell():
    out = run([(0.5, 0.5)], (3, "Tp4", "판단 보류"), (1, "CO2", "판단 보류"))
    assert (out["hold_rules"] == "채널 판단 보류").all()
    assert (out["hold_channels"] == "CO2,Tp4").all()
    assert out["reason"].str.contains("CO2 1시간 전 사유").all()


def test_all_rules_are_listed():
    out = run([(0.4, -0.2)], (0, "Tp4", "판단 보류"))
    assert out["hold_rules"].tolist() == ["채널 판단 보류,모델 차이", "채널 판단 보류,추정 음수,모델 차이"]


def test_review_channels_are_shown_and_heavier_verdict_wins():
    marks = [(0, "Fb", "주의"), (2, "Tp4", "대조 필요"), (1, "Tp4", "주의")]
    out = run([(0.5, 0.5)], *marks)
    assert (out["verdict"] == "표시").all() and (out["review_channels"] == "Fb,Tp4").all()
    assert out["reason"].str.contains("Tp4(대조 필요), Fb(주의)", regex=False).all()
    out = run([(0.5, 0.5)], *marks, (3, "Tp4", "판단 보류"))
    assert (out["hold_channels"] == "Tp4").all() and (out["review_channels"] == "Fb").all()


@pytest.mark.parametrize("back, held, noted", [(-1, False, False), (0, True, False), (3, True, False), (4, False, True), (167, False, True), (168, False, False)])
def test_window_edges(back, held, noted):
    out = run([(0.5, 0.5)], (back, "Tp4", "판단 보류"))
    assert (out["verdict"] == ("보류" if held else "표시")).all()
    assert out["reason"].str.contains("다. 입력 4시간보다 앞선 168시간 안의 판단 보류 칸(", regex=False).tolist() == [noted, False]  # 판정 사유와 다른 문장이다


def test_nothing_after_cutoff_changes_the_table():
    s, r = sensor((2, "Fb", "주의")), samples((0.5, 0.5), (0.5, 0.2))
    changed = s.copy()
    changed.loc[changed["time"] > CUT, ["verdict", "reason"]] = ["판단 보류", "나중 일."]
    pd.testing.assert_frame_equal(sv.judge(r, s, WIDTHS, LIMITS), sv.judge(r, changed, WIDTHS, LIMITS))


def test_each_sample_uses_its_own_window():
    r = samples((0.5, 0.5), (0.5, 0.5), cutoffs=[CUT + pd.Timedelta("9h"), CUT]).iloc[[1, 0]]
    out = sv.judge(r, sensor((0, "Tp4", "판단 보류")), WIDTHS, LIMITS).set_index(["sample_id", "model"])["verdict"]
    assert out["S1"].tolist() == ["보류", "보류"] and out["S0"].tolist() == ["표시", "표시"]


def test_bad_input_is_refused():
    s, r = sensor(), samples((0.5, 0.5))
    with pytest.raises(ValueError):
        sv.judge(pd.concat([r, r]), s, WIDTHS, LIMITS)
    with pytest.raises(ValueError):
        sv.judge(r, s[s["time"] != T[50]], WIDTHS, LIMITS)
    with pytest.raises(ValueError):
        sv.judge(r, s.iloc[1:], WIDTHS, LIMITS)
    with pytest.raises(ValueError):
        sv.judge(r.assign(process_cutoff=T[100]), s, WIDTHS, LIMITS)


def test_summary_counts():
    d = run([(0.5, 0.5)] * 3 + [(0.5, 0.2)], (0, "Fb", "주의")).reset_index()
    d = d[d["model"] == "hgb"].assign(si=[0.5, 0.71, 0.9, 0.95])
    assert sv.sensor_by_hold(d) == {"센서 이상 있음": {"보류": 1, "표시": 3}, "센서 이상 없음": {"보류": 0, "표시": 0}}
    assert sv.rule_counts(d) == {"any": {"채널 판단 보류": 0, "추정 음수": 0, "모델 차이": 1}, "exact": {"모델 차이": 1}}
    assert sv.high_si(d) == {"n": 2, "held": 1, "big": 2, "big_held": 1, "big_shown": 1}
    p = sv.performance(d)
    assert (p["held"], p["big_held"], p["big_shown"], p["big_held_if_random"]) == (1, 1, 2, 0.75)


@needs_outputs
def test_saved_table():
    out, rules = pd.read_parquet(OUTPUTS / "3_si_verdict.parquet"), pd.read_parquet(OUTPUTS / "3_rule_inputs.parquet")
    assert list(out) == COLUMNS  # 실측 열이 없다
    assert len(out) == 2 * len(rules) and not out.duplicated(["sample_id", "model"]).any()
    assert not out.isna().any(axis=None)
    assert out["reason"].str.endswith("다.").all() and out["reason"].str.count(r"다\.").between(1, 2).all()
    assert (out["process_cutoff"] <= out["sample_time"] - pd.Timedelta("1h")).all()
    assert ((out["verdict"] == "보류") == (out["hold_rules"] != "")).all()
    assert (out["hold_rules"].str.contains("채널 판단 보류") == (out["hold_channels"] != "")).all()
    assert (out["low90"] < out["estimate"]).all() and (out["estimate"] < out["high90"]).all()


@needs_outputs
def test_window_times_do_not_pass_the_cutoff():
    rules, sensor_table, _, _ = sv.load_inputs()
    grid, cut = sv.verdict_grid(sensor_table), rules["process_cutoff"].to_numpy()
    for newest, oldest in ((1, sv.INPUT_HOURS), (sv.INPUT_HOURS + 1, si_eval.WINDOW)):
        times = grid.index.to_numpy()[sv.window_positions(grid, cut, newest, oldest)]
        assert (times.max(axis=1) == cut - np.timedelta64(newest - 1, "h")).all()
        assert (times.min(axis=1) == cut - np.timedelta64(oldest - 1, "h")).all()


@needs_outputs
def test_limits_match_si_eval_summary():
    saved = json.loads((OUTPUTS / "3_summary.json").read_text("utf-8"))["abstain"]["thresholds"]
    assert sv.load_inputs()[3] == saved[str(si_eval.MAIN_CAP)]
