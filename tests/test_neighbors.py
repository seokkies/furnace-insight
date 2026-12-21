"""유사 사례 검색: 시간 누출, 겹침, DTW 계산, 극단값 채널 제외, 모자랄 때의 동작."""
import numpy as np
import pandas as pd
import pytest

from furnace import data, neighbors as nb

CAPS_OFF = {w: np.inf for w in nb.WINDOWS}


@pytest.fixture(scope="module")
def index():
    return nb.load_index()


@pytest.fixture(scope="module")
def queries(index):
    """2013~16년에 고르게 걸친 질의 120건."""
    return index["sample_id"][np.linspace(200, len(index["sample_id"]) - 1, 120).astype(int)]


def plain_dtw(a, b, r):
    w = len(a)
    memo = {}

    def go(i, j):
        if i < 0 or j < 0 or abs(i - j) > r:
            return np.inf
        if (i, j) not in memo:
            before = 0 if i == j == 0 else min(go(i - 1, j - 1), go(i - 1, j), go(i, j - 1))
            memo[i, j] = np.mean((a[i] - b[j]) ** 2) + before
        return memo[i, j]

    return np.sqrt(go(w - 1, w - 1) / w)


@pytest.mark.parametrize("window", nb.WINDOWS)
def test_dtw_matches_plain_recursion(window):
    rng = np.random.default_rng(0)
    q, c = rng.normal(size=(window, 3)), rng.normal(size=(5, window, 3))
    r = nb.band(window)
    got = nb.dtw(q, c, r)
    assert np.allclose(got, [plain_dtw(q, x, r) for x in c])
    assert (got <= np.sqrt(((c - q) ** 2).mean(axis=(1, 2))) + 1e-12).all()


def test_dtw_forgives_shift_inside_band():
    x = np.zeros((24, 1))
    x[10] = 5
    cands = np.stack([np.roll(x, 2, axis=0), np.roll(x, 9, axis=0)])
    near, far = nb.dtw(x, cands, nb.band(24))
    assert near == 0 and far > 1


@pytest.mark.parametrize("window", nb.WINDOWS)
def test_no_future_no_overlap(index, queries, window):
    """상한을 풀어 후보를 가장 많이 받는 조건에서도 질의 창 시작 이후의 것은 없어야 한다."""
    loose = index | {"caps": CAPS_OFF}
    found = 0
    for q in queries:
        for ix in (index, loose):
            r = nb.search(ix, q, window)
            c = r["cases"]
            # 질의 창은 시료보다 1시간 이상 앞에서 끝난다
            t = pd.to_datetime(q[1:], format="%Y%m%d%H%M")
            assert r["end"] <= t - data.HOUR and r["end"] - r["start"] == (window - 1) * data.HOUR
            assert len(c) <= 5 and (c["distance"] <= r["cap"]).all()
            assert (c["end"] < r["start"]).all() and (c["sample_time"] < r["start"]).all()
            assert (c["sample_time"] - c["end"] >= data.HOUR).all()
            s = c.sort_values("start")
            assert (s["start"].iloc[1:].to_numpy() > s["end"].iloc[:-1].to_numpy()).all()
            assert c["distance"].is_monotonic_increasing
            found += len(c)
    assert found > 500


def test_future_values_do_not_change_result(index):
    """질의 창 시작 이후의 Si(질의 실측 포함)와 질의 창 뒤의 공정값을 바꿔도 결과가 같다."""
    before = nb.search(index, nb.CASE, 24)
    si, z, extreme = index["si"].copy(), index["z"].copy(), index["extreme"].copy()
    start, end, n = nb.query_window(index, nb.CASE, 24)
    si[n:], z[end + 1 :], extreme[end + 1 :] = 99.0, 99.0, True
    after = nb.search(index | {"si": si, "z": z, "extreme": extreme}, nb.CASE, 24)
    pd.testing.assert_frame_equal(before["cases"], after["cases"])
    assert len(before["cases"]) > 0 and before["excluded"] == after["excluded"]


def test_boundary_sample_is_excluded(index):
    """시료 시각이 질의 창 첫 행과 같으면 후보가 아니다."""
    start, _, n = nb.query_window(index, nb.CASE, 12)
    times = index["sample_time"].copy()
    times[n - 1] = nb.time_at(index, start)
    assert nb.query_window(index | {"sample_time": times}, nb.CASE, 12)[2] == n - 1


def test_extreme_channel_option(index):
    on, off = nb.search(index, nb.CASE, 24), nb.search(index, nb.CASE, 24, exclude_extreme=False)
    assert on["excluded"] == ["Tp4"] and off["excluded"] == []
    # 뺀 채널의 값은 거리에 들어가지 않는다
    z = index["z"].copy()
    start, end, _ = nb.query_window(index, nb.CASE, 24)
    z[start : end + 1, list(index["channels"]).index("Tp4")] = -50
    again = nb.search(index | {"z": z}, nb.CASE, 24)
    pd.testing.assert_frame_equal(on["cases"], again["cases"])


def test_shortage_is_not_filled(index):
    tight = nb.search(index | {"caps": {24: 1e-6}}, nb.CASE, 24)
    assert len(tight["cases"]) == 0 and "0건" in tight["note"]
    early = nb.search(index | {"caps": CAPS_OFF}, "2013-01-05 00:00", 24)
    assert 0 < len(early["cases"]) < 5 and early["note"]
    blocked = nb.search(index | {"extreme": np.ones_like(index["extreme"])}, nb.CASE, 24)
    assert len(blocked["cases"]) == 0 and "검색하지 않았다" in blocked["note"]


def test_query_by_time_equals_query_by_sample(index):
    a, b = nb.search(index, nb.CASE, 6), nb.search(index, pd.Timestamp("2016-03-01 00:10"), 6)
    pd.testing.assert_frame_equal(a["cases"], b["cases"])
    assert a["end"] == pd.Timestamp("2016-02-29 23:00")
    with pytest.raises(ValueError):
        nb.search(index, "2012-12-31", 6)


def test_violations_counter_sees_bad_rows():
    t = pd.Timestamp("2015-01-10")
    row = {"sample_id": "a", "window": 6, "exclude_extreme": True, "query_start": t}
    bad = pd.DataFrame([
        row | {"cand_start": t - 10 * data.HOUR, "cand_end": t - 5 * data.HOUR, "cand_sample_time": t},
        row | {"cand_start": t - 6 * data.HOUR, "cand_end": t - data.HOUR, "cand_sample_time": t - data.HOUR},
    ])
    assert nb.violations(bad) == nb.violations(bad[::-1]) == {"late": 1, "overlap": 1}
