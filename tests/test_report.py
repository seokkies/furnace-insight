"""작은 표로 양식의 규칙을 보고, 실제 결과 표가 있으면 실은 숫자를 조회 함수의 값과 하나씩 맞춰 본다."""
import csv
import io
import re
from datetime import datetime, timedelta

import matplotlib
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from furnace import data, report, store
from test_store import CASE, SI, UNSEARCHED, T, real, write_tables

CUTOFF = datetime(2016, 2, 29, 23)
LATER = 7777.25  # 기준 시각 뒤 기록에만 있는 값
QUIET = "S201512301115"


def edit(folder, name, change):
    path = folder / f"{name}.parquet"
    change(pd.read_parquet(path)).to_parquet(path, index=False)


@pytest.fixture
def tables(tmp_path, monkeypatch):
    write_tables(tmp_path)
    monkeypatch.setattr(data, "OUTPUTS", tmp_path)

    def add_later(d):
        more = d[d["time"] == T(CUTOFF)].assign(time=T(CUTOFF) + pd.Timedelta("1h"), observed=LATER, verdict="대조 필요", reason="나중 기록")
        return pd.concat([d, more], ignore_index=True)

    edit(tmp_path, "2_sensor_verdict", add_later)
    return tmp_path


def blocks(r, kind):
    return [b[1:] for b in r["blocks"] if b[0] == kind]


def table(r, first_column):
    """첫 열 이름으로 찾은 표의 행. 표를 싣지 않았으면 빈 목록."""
    return next((rows for columns, _, rows in blocks(r, "table") if columns[0] == first_column), [])


def texts(r):
    return "\n".join(str(b) for b in r["blocks"])


def same(text, value, digits=3):
    """적은 글이 값을 그 자릿수로 줄인 것인가. 값이 없으면 숫자가 아니어야 한다."""
    if value is None:
        return not re.search(r"\d", text)
    return len(text.rpartition(".")[2]) == digits and abs(float(text.replace(",", "")) - value) <= 0.5 * 10**-digits + 1e-9


def mismatches(r, sample_id, reveal=False, window=24):
    """보고서의 숫자를 store 값과 하나씩 맞춘다. (대조한 수, 어긋난 것)."""
    checks = []
    check = lambda name, text, value, digits=3: checks.append((name, text, value, same(text, value, digits)))
    found, similar = store.comparison(sample_id, reveal), store.neighbors(sample_id, window)
    cutoff = found["process_cutoff"]
    cells = store.evidence(cutoff - timedelta(hours=window - 1), cutoff)["rows"]
    events = store.events_until(cutoff - timedelta(hours=window - 1), cutoff)
    said = "\n".join(t for t, in blocks(r, "text"))

    for row, m in zip(table(r, "모델"), found["models"], strict=True):
        check("추정", row[2], m["estimate"])
        for text, key in zip(row[3].split(" ~ "), ("low90", "high90"), strict=True):
            check(key, text, m[key])
        checks.append(("판정", row[4:], m["verdict"], row[4:] == [m["verdict"], ", ".join(m["hold_rules"]) or "없음"]))
        checks.append(("사유", "", m["reason"], f"사유: {m['reason']}" in said))
    if found["model_gap"] is not None:
        check("차이", re.search(r"두 추정의 차이: ([\d.]+)%p", said)[1], found["model_gap"])
    if reveal:
        actual, errors = re.search(r"실측 Si\(%\): (\S+) / 오차\(추정-실측, %p\): (.+)", said).groups()
        check("실측", actual, found["si"])
        for text, m in zip(errors.split(", "), found["models"], strict=True):
            check("오차", text.split()[-1], m["error"])

    for channel, verdict, when, observed, restored, reason in table(r, "채널"):
        stamps = [datetime.fromisoformat(s) for s in re.findall(r"\d{4}-\d\d-\d\d \d\d:\d\d", when)]
        group = [c for c in cells if (c["channel"], c["verdict"], c["reason"]) == (channel, verdict, reason)]
        checks.append(("묶음", when, len(group), bool(group) and when.endswith(f", {len(group)}칸") and [stamps[0], stamps[-1]] == [group[0]["time"], group[-1]["time"]]))
        last = group[-1]
        digits = lambda v: 1 if v is not None and abs(v) >= 100 else 3
        check("기록값", observed, last["observed"], digits(last["observed"]))
        value, _, width = restored.partition(" (±")
        check("복원값", value, last["restored"], digits(last["restored"]))
        if width:
            check("허용 폭", width.rstrip(")"), last["tolerance"], digits(last["tolerance"]))
    odd = sum(c["verdict"] != "사용" for c in cells)
    if odd:
        checks.append(("칸 수", "", odd, f"구간의 {len(cells)}칸(시각×채널) 중 ‘사용’이 아닌 칸은 {odd}칸" in said))
    elif not cells:
        checks.append(("칸 수", "", 0, "센서 판정 기록이 없다" in said and not table(r, "채널")))
    else:
        checks.append(("칸 수", "", 0, f"구간의 {len(cells)}칸(시각×채널)이 모두" in said and not table(r, "채널")))

    checks.append(("사건 수", "", len(events), f"겹치는 사건은 {len(events)}건" in said))
    for row, e in zip(table(r, "사유"), events):
        ended = e["end"] < cutoff
        expected = [report.FLAGS[e["flag"]], f"{e['start']:%Y-%m-%d %H:%M}", f"{e['end']:%Y-%m-%d %H:%M}" if ended else "기준 시각까지 이어짐",
                    e["kind"] if ended else "미정", ", ".join(e["channels"])]
        checks.append(("사건", row, expected, row == expected))

    for row, c in zip(table(r, "순위"), similar["cases"], strict=True):
        expected = [str(c["rank"]), c["cand_sample_id"], f"{c['cand_sample_time']:%Y-%m-%d %H:%M}", f"{c['cand_start']:%Y-%m-%d %H:%M} ~ {c['cand_end']:%Y-%m-%d %H:%M}"]
        checks.append(("사례", row[:4], expected, row[:4] == expected))
        check("과거 Si", row[4], c["cand_si"])
        check("거리", row[5], c["distance"])
    if similar["searched"]:
        near, recent = re.search(r"유사 사례 (\S+), 직전 기록 (\S+)\. ", said).groups()
        check("유사 중앙값", near, similar["similar"])
        check("직전 중앙값", recent, similar["recent"])
        checks.append(("사례 수", "", similar["n_cases"], f"결과 {similar['n_cases']}건" in said))
    return len(checks), [c[:3] for c in checks if not c[3]]


def drawn(r):
    with matplotlib.rc_context({"font.family": report.find_font()}):
        pages = report.draw(r, report.find_font())
        boxes = []
        for fig in pages:
            page = fig.axes[0]
            renderer = FigureCanvasAgg(fig).get_renderer()
            boxes.append([(t.get_text(), t.get_window_extent(renderer)) for t in page.texts if t.get_text().strip()])
            size = fig.bbox
            for text, b in boxes[-1]:
                assert b.x0 >= 0 and b.x1 <= size.width * (1 - 30 / report.PAGE_W) and b.y0 >= 0 and b.y1 <= size.height, text
            for ax in fig.axes[1:]:  # 그림과 축 글자가 글과 겹치지 않는다
                boxes[-1].append(("그림", ax.get_tightbbox(renderer)))
    for items in boxes:
        for i, (a, p) in enumerate(items):
            for b, q in items[i + 1 :]:
                wide, high = min(p.x1, q.x1) - max(p.x0, q.x0), min(p.y1, q.y1) - max(p.y0, q.y0)
                assert wide <= 0.5 or high <= 2.5, f"겹침: {a!r} / {b!r}"
    return boxes


def test_numbers_match_store(tables):
    for reveal in (False, True):
        n, wrong = mismatches(report.compose(CASE, reveal=reveal), CASE, reveal)
        assert n > 20 and wrong == []
    assert mismatches(report.compose(UNSEARCHED), UNSEARCHED)[1] == []
    # 대조가 어긋난 숫자를 실제로 잡는지 본다
    r = report.compose(CASE)
    table(r, "모델")[0][2] = "0.436"
    assert [w[0] for w in mismatches(r, CASE)[1]] == ["추정"]


def test_actual_stays_out_unless_revealed(tables):
    hidden, shown = report.compose(CASE), report.compose(CASE, reveal=True)
    assert "0.739" not in texts(hidden) and "실측 Si(%)" not in texts(hidden) and "오차(" not in texts(hidden)
    assert "실측 Si(%): 0.739" in texts(shown)
    before = [p.read_bytes() for p in report.export(CASE)]
    assert str(SI).encode() not in before[1]
    # 실측이 달라져도 숨긴 결과물은 바이트까지 같아야 한다
    open_before = report.export(CASE, reveal=True)[0].read_bytes()
    edit(tables, "0_si", lambda d: d.assign(si=0.1234))
    edit(tables, "4_neighbors_queries", lambda d: d.assign(si=0.1234))
    assert [p.read_bytes() for p in report.export(CASE)] == before
    assert report.export(CASE, reveal=True)[0].read_bytes() != open_before
    assert [p.read_bytes() for p in (tables / f"5_report_{CASE}.pdf", tables / f"5_evidence_{CASE}.csv")] == before  # 실측을 실은 판이 덮지 않는다


def test_nothing_after_cutoff(tables):
    r = report.compose(CASE)
    assert max(c["time"] for c in r["evidence"]) == CUTOFF
    assert "나중 기록" not in texts(r) and str(LATER) not in texts(r)
    assert max(c["time"] for _, cells in blocks(r, "figure") for c in cells) == CUTOFF
    # 끝나지 않은 사건은 끝 시각과 구분을 적지 않는다. 기준 시각에 끝난 사건도 그때는 끝난 줄 모른다
    rows = {row[0]: row[2:] for row in table(r, "사유")}
    going = ["기준 시각까지 이어짐", "미정", "Tp4"]
    assert rows == {report.FLAGS["out_of_range"]: going, report.FLAGS["over_1500"]: going}
    edit(tables, "1_flags", lambda d: d[(d["flag"] != "over_1500") | (d["time"] < T(CUTOFF))])
    rows = {row[0]: row[2:] for row in table(report.compose(CASE), "사유")}
    assert rows[report.FLAGS["over_1500"]] == ["2016-02-29 22:00", "단독", "Tp4"]
    # 기준 시각 뒤의 표시를 모두 지워도 보고서가 같다
    before = texts(report.compose(CASE))
    edit(tables, "1_flags", lambda d: d[d["time"] <= T(CUTOFF)])
    assert texts(report.compose(CASE)) == before


def test_evidence_csv_keeps_full_values(tables):
    edit(tables, "2_sensor_verdict", lambda d: d.assign(observed=d["observed"] + 0.1 + 1e-13))
    r = report.compose(CASE)
    raw = report.evidence_csv(r["evidence"])
    assert raw.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    cells = store.evidence("2016-02-29T00:00", CUTOFF)["rows"]
    assert len(rows) == len(cells) == 12
    number = lambda s: float(s) if s else None
    for row, c in zip(rows, cells):
        assert (row["sample_id"], row["process_cutoff"], row["time"], row["channel"]) == (CASE, str(CUTOFF), str(c["time"]), c["channel"])
        assert [number(row[k]) for k in ("observed", "restored", "tolerance")] == [c[k] for k in ("observed", "restored", "tolerance")]
        assert (row["verdict"], row["reason"], row["flags"], row["event_id"]) == (c["verdict"], c["reason"], ",".join(c["flags"]), c["event_id"] or "")


def test_unsearched_differs_from_zero_cases(tables):
    assert "찾아 두지 않은 시료" in texts(report.compose(UNSEARCHED))
    none = texts(report.compose(CASE, window=12))
    assert "찾아 두지 않은 시료" not in none and "결과 0건" in none and "거리 상한 안의 사례가 0건이다" in none


def test_opinion_changes_only_its_box(tables):
    path = tables / "의견.txt"
    path.write_text("Tp4 는 $현장$ 기록과 대조 예정\n추정은 0.9 로 본다", "utf-8-sig")
    written = path.read_bytes()
    plain, noted = report.compose(CASE), report.compose(CASE, opinion=report.read_opinion(path))
    assert [(a[0], b[0]) for a, b in zip(plain["blocks"], noted["blocks"], strict=True) if a != b] == [("opinion", "opinion")]
    assert plain["evidence"] == noted["evidence"]
    assert "$현장$" in str(drawn(noted))
    blank = [p.read_bytes() for p in report.export(CASE)]
    pdf, table_csv = [p.read_bytes() for p in report.export(CASE, opinion_path=path)]
    assert pdf != blank[0] and table_csv == blank[1]
    assert path.read_bytes() == written


def test_opinion_file_problems(tables, capsys):
    blank = [p.read_bytes() for p in report.export(CASE)]
    assert [p.read_bytes() for p in report.export(CASE, opinion_path=tables / "없음.txt")] == blank
    assert "없음.txt" in capsys.readouterr().err
    (tables / "cp949.txt").write_bytes("의견".encode("cp949"))
    (tables / "그림글자.txt").write_text("확인 \U0001f44d", "utf-8")
    own = tables / f"5_evidence_{CASE}.csv"
    for bad in (tables / "cp949.txt", tables / "그림글자.txt", own):
        with pytest.raises(report.ReportError):
            report.export(CASE, opinion_path=bad)
    assert own.read_bytes() == blank[1]


def test_export_is_reproducible(tables):
    first = [p.read_bytes() for p in report.export(CASE)]
    assert [p.read_bytes() for p in report.export(CASE)] == first
    assert b"CreationDate" not in first[0] and b"ModDate" not in first[0]


def test_missing_font_is_an_error(tables, monkeypatch):
    monkeypatch.setattr(report, "FONTS", ["없는 글꼴"])
    with pytest.raises(report.ReportError, match="한글 글꼴"):
        report.export(CASE)
    assert not list(tables.glob("5_*"))


def test_long_and_many_rows_fit(tables):
    reason = "2013년 범위를 벗어남, 1시간 변화가 큼, 같은 시각에 벗어난 채널이 많고 " * 3
    hours = pd.date_range("2016-02-29 00:00", periods=24, freq="h")
    cells = [{"time": t, "channel": c, "observed": 29849.15, "restored": 17828.07, "tolerance": 4000.5, "verdict": "대조 필요",
              "reason": f"{reason}{i}", "flags": "jump", "event_id": None} for i, t in enumerate(hours) for c in data.CHANNELS]
    edit(tables, "2_sensor_verdict", lambda d: pd.DataFrame(cells))
    # 사유마다 한 시각씩 건너 표시해 사건이 22건이 되게 한다
    many = [{"time": hours[i], "channel": c, "flag": flag} for flag, first in (("jump", 0), ("local", 1)) for i in range(first, 22, 2) for c in data.CHANNELS]
    edit(tables, "1_flags", lambda d: pd.DataFrame(many))
    edit(tables, "3_si_verdict", lambda d: d.assign(reason=reason * 2))
    r = report.compose(CASE, opinion="붙여쓴긴의견" * 400)
    assert len(table(r, "채널")) == len(table(r, "사유")) == report.MAX_ROWS
    assert "묶음 648행 중 10행만" in texts(r) and "사건 22행 중 10행만" in texts(r)
    assert [row[1] for row in table(r, "사유")] == [f"{t:%Y-%m-%d %H:%M}" for t in hours[21:11:-1]]  # 늦은 사건부터 남긴다
    assert mismatches(r, CASE)[1] == []
    pages = drawn(r)
    assert len(pages) <= 4 and "줄 중 20줄만 실었다" in str(pages)


def test_everything_composed_is_drawn(tables):
    r = report.compose(CASE, reveal=True, opinion="첫 줄\n둘째 줄")
    squeeze = lambda s: re.sub(r"\s", "", s)
    on_page = squeeze("".join(text for page in drawn(r) for text, _ in page))
    for kind, *args in r["blocks"]:
        if kind in ("title", "heading", "text", "opinion"):
            assert squeeze(args[0]) in on_page
        elif kind == "table":
            assert all(squeeze(cell) in on_page for row in [args[0], *args[2]] for cell in row)


def test_command_line(tables, capsys):
    report.main([CASE])
    assert [line.rpartition("5_")[2] for line in capsys.readouterr().out.split()] == [f"report_{CASE}.pdf", f"evidence_{CASE}.csv"]
    for bad in ("S209901010000", "../S201603010010"):
        with pytest.raises(SystemExit, match="보고서를 내지 못했다"):
            report.main([bad])


@real
def test_real_reports_match_store():
    verdict = pd.read_parquet(data.OUTPUTS / "3_si_verdict.parquet", columns=["sample_id"])["sample_id"].drop_duplicates()
    # S201408260720 은 센서 묶음이, S201504181620 은 ‘사용’이 아닌 칸이 가장 많은 축에 든다
    for sample_id in [CASE, QUIET, "S201408260720", "S201504181620", *verdict.sample(20, random_state=42)]:
        for reveal in (False, True):
            r = report.compose(sample_id, reveal=reveal)
            assert mismatches(r, sample_id, reveal)[1] == [], sample_id
            assert len(drawn(r)) <= 3, sample_id  # 이상이 없는 시료는 한 쪽에 끝난다
