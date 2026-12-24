"""검토 보고서: 시료 하나의 센서 판정, Si 추정 판정과 근거를 정해진 양식의 PDF 와 근거 CSV 로 낸다.

숫자는 모두 store 의 조회 함수에서 얻고, 공정 기준 시각보다 뒤의 센서 기록은 읽지 않는다.
compose 가 실을 글과 숫자를 정하고 draw 는 그대로 그리기만 한다. 자릿수는 compose 에서만 줄인다.

사건 표의 끝 시각은 사건이 끝난 뒤에야 정해진다. 기준 시각에 끝나지 않은 사건은 끝 시각과
단독·동시 구분을 적지 않고, 채널도 기준 시각까지 표시가 붙은 것만 적는다.

실측 Si 와 오차는 --reveal 을 줄 때만 PDF 에 싣는다. 담당자 의견은 사람이 쓴 UTF-8 텍스트 파일을 읽어
의견 칸에만 싣는다. 같은 시료를 같은 조건으로 다시 내보내면 두 파일의 바이트가 같다.

    python -m furnace.report S201603010010
    python -m furnace.report S201603010010 --reveal --opinion 의견.txt

outputs/5_report_<시료>.pdf     검토 보고서
outputs/5_evidence_<시료>.csv   구간의 시각×채널 근거 전부. 값을 반올림하지 않는다
"""
import argparse
import csv
import io
import math
import sys
from functools import lru_cache
from pathlib import Path

import matplotlib
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font, LoadFlags

from furnace import data, store
from furnace.neighbors import WINDOWS
from furnace.sensor_verdict import CAUTION, CHECK, FLAGS, HOLD, USE

FONTS = ["Malgun Gothic", "NanumGothic", "NanumBarunGothic", "Noto Sans KR", "Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"]
MODEL_NAMES = {"hgb": "기본 추정(hgb)", "ridge27": "비교 추정(ridge27)"}
MAX_ROWS = 10  # 센서 묶음과 사건 표에 싣는 행. 나머지는 몇 행 중 몇 행인지 적는다
MAX_OPINION_LINES = 20
CELL_FIELDS = ["time", "channel", "observed", "restored", "tolerance", "verdict", "reason", "flags", "event_id"]

PAGE_W, PAGE_H, MARGIN, BOTTOM = 595.28, 841.89, 45, 795  # A4, 포인트. y 는 위에서 아래로 잰다
WIDTH = PAGE_W - 2 * MARGIN
INK, MUTED, LINE, BLUE, ORANGE = "#191919", "#5f5f5f", "#c9c9c9", "#257de0", "#f47230"

NOTES = [
    "‘사용’은 이상 표시가 없다는 뜻이고 정상이라는 보증이 아니다. ‘주의’, ‘대조 필요’, ‘판단 보류’도 기록을 그대로 쓸 수 있는지를 "
    "가린 것이며 설비의 고장이나 원인을 진단한 결과가 아니다. 고장·교정 이력이 없어 확인할 수 없다.",
    "‘표시’는 보류 규칙에 걸리지 않았다는 뜻이고 추정이 정확하다는 뜻이 아니다. ‘보류’는 추정을 그대로 쓰지 말라는 뜻이며 틀렸다는 뜻이 아니다.",
    "복원값은 다른 채널로 낸 추정이다. 실제 값이 아니며 원본 기록을 바꾸지 않는다.",
    "90% 구간의 폭은 2014년 추정 오차로 정했다. 이 시료의 Si 가 구간 안에 있다는 보증이 아니다.",
    "Si 기록 시각이 채취 시각인지 결과 등록 시각인지 알 수 없다. 공정 기록을 시료보다 1시간 이상 앞선 정시까지만 쓰는 것은 가정이다.",
    "한 고로의 끝난 기록이다. 다른 고로에서도 통한다고 볼 근거는 없다.",
    "자료: Trofimov, Mendeley Data v1, doi 10.17632/6d7jbc7tb5.1, CC BY 4.0.",
]


class ReportError(ValueError):
    """보고서를 낼 수 없다."""


# ---------------------------------------------------------------- 글과 숫자
def si_text(value):
    return "없음" if value is None else f"{value:.3f}"


def cell_text(value, missing):
    """채널마다 크기가 1 안팎에서 수만까지라 100 이상은 한 자리, 그보다 작으면 세 자리까지 적는다."""
    if value is None:
        return missing
    return f"{value:,.1f}" if abs(value) >= 100 else f"{value:.3f}"


def hour(t):
    return f"{t:%Y-%m-%d %H:%M}"


def _cut(rows, what):
    """표에 실을 앞쪽 행과, 줄였을 때 덧붙일 문장."""
    if len(rows) <= MAX_ROWS:
        return rows, []
    return rows[:MAX_ROWS], [("text", f"{what} {len(rows)}행 중 {MAX_ROWS}행만 실었다. 시각별 근거는 근거 CSV 에 모두 있다.")]


def _si_blocks(found):
    columns = ["모델", "학습 연도", "추정 Si(%)", "90% 구간(%)", "판정", "걸린 보류 규칙"]
    widths = [0.2, 0.13, 0.13, 0.2, 0.1, 0.24]
    rows = [
        [MODEL_NAMES.get(m["model"], m["model"]), m["train_years"], si_text(m["estimate"]),
         f"{si_text(m['low90'])} ~ {si_text(m['high90'])}", m["verdict"], ", ".join(m["hold_rules"]) or "없음"]
        for m in found["models"]
    ]
    blocks = [("heading", "2. Si 추정 판정"), ("table", columns, widths, rows)]
    gap = found["model_gap"]
    blocks.append(("text", "두 추정의 차이: " + ("한쪽 추정이 없어 내지 않음" if gap is None else f"{si_text(gap)}%p")))
    blocks += [("text", f"{MODEL_NAMES.get(m['model'], m['model'])} 사유: {m['reason']}") for m in found["models"]]
    if found["si_revealed"]:
        errors = ", ".join(f"{MODEL_NAMES.get(m['model'], m['model'])} {si_text(m['error'])}" for m in found["models"])
        blocks.append(("text", f"실측 Si(%): {si_text(found['si'])} / 오차(추정-실측, %p): {errors}"))
    return blocks


def _sensor_blocks(cells):
    """‘사용’이 아닌 칸을 채널·판정·사유가 같은 것끼리 묶어 한 행으로 적는다. 값은 묶음의 마지막 시각 것이다."""
    groups = {}
    for r in cells:
        if r["verdict"] != USE:
            groups.setdefault((r["verdict"], r["channel"], r["reason"]), []).append(r)
    count = {v: sum(len(g) for k, g in groups.items() if k[0] == v) for v in (HOLD, CHECK, CAUTION)}
    blocks = [("heading", "3. 센서 판정")]
    if not cells:
        return [*blocks, ("text", "이 구간에는 센서 판정 기록이 없다.")]
    if not groups:
        return [*blocks, ("text", f"구간의 {len(cells)}칸(시각×채널)이 모두 ‘사용’이다. 이상 표시가 없다는 뜻이며 정상 보증은 아니다.")]
    said = ", ".join(f"{v} {n}칸" for v, n in count.items() if n)
    blocks.append(("text", f"구간의 {len(cells)}칸(시각×채널) 중 ‘사용’이 아닌 칸은 {sum(count.values())}칸이다({said}). "
                           "채널·판정·사유가 같은 칸을 한 행으로 묶었고, 기록값과 복원값은 묶음의 마지막 시각 것이다. 단위는 원본 기록을 따른다."))
    order = list(count)
    ranked = sorted(groups.items(), key=lambda g: (order.index(g[0][0]), -g[1][-1]["time"].timestamp(), data.CHANNELS.index(g[0][1])))
    rows = []
    for (verdict, channel, reason), g in ranked:
        last = g[-1]
        restored = cell_text(last["restored"], "복원값 없음")
        if last["restored"] is not None and last["tolerance"] is not None:
            restored += f" (±{cell_text(last['tolerance'], '')})"
        when = hour(last["time"]) if len(g) == 1 else f"{hour(g[0]['time'])} ~ {hour(last['time'])}"
        rows.append([channel, verdict, f"{when}, {len(g)}칸", cell_text(last["observed"], "기록 없음"), restored, reason])
    rows, cut = _cut(rows, "묶음")
    columns = ["채널", "판정", "시각과 칸 수", "기록값", "복원값(허용 폭)", "사유"]
    return [*blocks, ("table", columns, [0.07, 0.11, 0.2, 0.1, 0.14, 0.38], rows), *cut]


def _event_blocks(found, cells, cutoff):
    blocks = [("heading", "4. 같은 구간과 겹치는 사건")]
    if not found["total"]:
        return [*blocks, ("text", "이 구간과 겹치는 사건은 0건이다.")]
    rows = []
    for e in found["events"]:
        going = e["end"] >= cutoff
        seen = {r["channel"] for r in cells if r["time"] >= e["start"] and e["flag"] in r["flags"]}
        channels = [c for c in e["channels"] if c in seen or not going]
        rows.append([e["event_id"], FLAGS.get(e["flag"], e["flag"]), hour(e["start"]),
                     "기준 시각까지 이어짐" if going else hour(e["end"]), "미정" if going else e["kind"], ", ".join(channels) or "-"])
    rows, cut = _cut(rows, "사건")
    return [
        *blocks,
        ("text", f"겹치는 사건은 {found['total']}건이다. 사유별로 따로 묶어 한 시각이 여러 사건에 들 수 있다. "
                 "기준 시각까지 이어진 사건은 끝과 단독·동시 구분을 정하지 않으며, 채널은 이 구간에서 표시가 붙은 것만 적는다."),
        ("table", ["사건", "사유", "시작", "끝", "구분", "채널"], [0.18, 0.24, 0.17, 0.17, 0.07, 0.17], rows),
        *cut,
    ]


def _neighbor_blocks(found):
    blocks = [("heading", "5. 유사 사례")]
    if not found["searched"]:
        return [*blocks, ("text", "찾아 두지 않은 시료다. 찾았는데 사례가 0건인 것과 다르다.")]
    excluded = f" 극단값이 있는 {', '.join(found['excluded'])} 채널은 빼고 찾았다." if found["excluded"] else ""
    note = f" {found['note']}." if found["note"] else ""
    blocks.append(("text", f"앞선 {found['window']}시간의 파형이 비슷했던 과거 구간을 찾은 결과 {found['n_cases']}건이다.{excluded}{note}"))
    if found["cases"]:
        rows = [[str(c["rank"]), c["cand_sample_id"], hour(c["cand_sample_time"]), f"{hour(c['cand_start'])} ~ {hour(c['cand_end'])}",
                 si_text(c["cand_si"]), f"{c['distance']:.3f}"] for c in found["cases"]]
        blocks.append(("table", ["순위", "과거 시료", "시료 시각", "비교한 구간", "과거 Si(%)", "거리"], [0.07, 0.18, 0.19, 0.34, 0.12, 0.1], rows))
    blocks.append(("text", f"과거 Si 중앙값(%): 유사 사례 {si_text(found['similar'])}, 직전 기록 {si_text(found['recent'])}. "
                           "거리는 파형이 닮은 정도이고 같은 결과가 나올 확률이 아니다. 추정의 근거로 쓰지 않는다."))
    return blocks


def _figure_blocks(cells):
    blocks = [("heading", "6. 근거 그림")]
    bad = {}
    for r in cells:
        if r["verdict"] != USE:
            bad[r["channel"]] = bad.get(r["channel"], 0) + 1
    if not bad:
        return [*blocks, ("text", "‘사용’이 아닌 채널이 없어 그림을 싣지 않는다.")]
    restorable = {r["channel"] for r in cells if r["restored"] is not None}
    channel = max(bad, key=lambda c: (c in restorable, bad[c], -data.CHANNELS.index(c)))
    return [
        *blocks,
        ("text", f"{channel} 채널의 기록값과 복원값. ‘사용’이 아닌 채널 가운데 복원값이 있는 것을 먼저 놓고 그런 칸이 가장 많은 것을 골랐다. "
                 "세로 막대는 복원값의 허용 폭이고, 값이 없는 시각은 비워 둔다."),
        ("figure", channel, [r for r in cells if r["channel"] == channel]),
    ]


def compose(sample_id, window=24, reveal=False, opinion=""):
    """보고서에 실을 글(blocks)과 근거 CSV 의 행(evidence). 의견은 opinion 블록에만 들어간다."""
    found = store.comparison(sample_id, reveal)
    similar = store.neighbors(sample_id, window)
    start, cutoff = similar["query_start"], similar["query_end"]
    cells = store.evidence(start, cutoff)["rows"]
    events = store.events(start, cutoff, limit=store.MAX_EVENTS)
    shown = "실측 Si 와 오차를 실었다" if found["si_revealed"] else "실측 Si 와 오차는 싣지 않았다"
    blocks = [
        ("title", f"검토 보고서 {sample_id}"),
        ("heading", "1. 시료와 공정 기준 시각"),
        ("table", ["시료", "시료 시각", "공정 기준 시각", "살핀 구간", "실측"], [0.18, 0.17, 0.17, 0.26, 0.22],
         [[sample_id, hour(found["sample_time"]), hour(cutoff), f"{hour(start)} ~ {hour(cutoff)}, {window}시간", shown]]),
        ("text", "센서 기록은 공정 기준 시각까지만 썼다. 센서 숫자는 근거 CSV 의 같은 시각·채널 행에서, "
                 "Si 추정과 유사 사례는 시료 이름으로, 사건은 사건 이름으로 결과 표에서 되짚는다. 여기서는 자릿수를 줄였다."),
        *_si_blocks(found),
        *_sensor_blocks(cells),
        *_event_blocks(events, cells, cutoff),
        *_neighbor_blocks(similar),
        *_figure_blocks(cells),
        ("heading", "7. 담당자 의견"),
        ("text", "사람이 따로 적는 칸이다. 위의 판정과 숫자에 반영하지 않는다."),
        ("opinion", opinion.strip()),
        ("heading", "8. 읽을 때 주의"),
        *[("text", f"- {n}") for n in NOTES],
    ]
    return {"sample_id": sample_id, "blocks": blocks, "evidence": [{"sample_id": sample_id, "process_cutoff": cutoff, **r} for r in cells]}


def evidence_csv(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, ["sample_id", "process_cutoff", *CELL_FIELDS])
    writer.writeheader()
    writer.writerows(r | {"flags": ",".join(r["flags"])} for r in rows)
    return out.getvalue().encode("utf-8-sig")


# ---------------------------------------------------------------- 그리기
def find_font():
    """설치된 한글 글꼴의 이름. 없으면 글자가 네모로 찍히므로 오류로 알린다."""
    for name in FONTS:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    raise ReportError(f"한글 글꼴을 찾지 못했다. {', '.join(FONTS)} 중 하나를 설치해야 한다")


@lru_cache(maxsize=None)
def _advance(name, char):
    """글자 하나의 폭. 글자 크기에 대한 비율이다."""
    font = FT2Font(font_manager.findfont(name, fallback_to_default=False))
    if not font.get_char_index(ord(char)):
        raise ReportError(f"글꼴 {name} 에 없는 글자가 있다: {char!r} (U+{ord(char):04X})")
    font.set_size(100, 72)
    return font.load_char(ord(char), flags=LoadFlags.NO_HINTING).linearHoriAdvance / 65536 / 100


def wrap(text, width, size, font):
    """width 포인트를 넘지 않게 줄을 나눈다. 빈칸에서 나누고, 한 낱말이 폭보다 길면 글자에서 나눈다."""
    measure = lambda s: sum(_advance(font, c) for c in s) * size
    lines = []
    for paragraph in text.expandtabs(4).split("\n"):
        line = ""
        for word in paragraph.split(" "):
            joined = f"{line} {word}" if line else word
            if measure(joined) <= width:
                line = joined
                continue
            if line:
                lines.append(line)
            line = ""
            for c in word:
                if line and measure(line + c) > width:
                    lines.append(line)
                    line = ""
                line += c
        lines.append(line)
    return lines


class _Pages:
    """위에서 아래로 채우고 자리가 모자라면 다음 쪽으로 넘긴다."""

    def __init__(self, font):
        self.font, self.figures = font, []
        self.new_page()

    def new_page(self):
        fig = Figure(figsize=(PAGE_W / 72, PAGE_H / 72))
        self.ax = fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, PAGE_W), ylim=(PAGE_H, 0))
        self.ax.axis("off")
        self.figures.append(fig)
        self.y = MARGIN

    def need(self, height):
        if self.y + height > BOTTOM:
            self.new_page()

    def put(self, x, y, text, size, **style):
        self.ax.text(x, y + size, text, fontsize=size, va="baseline", parse_math=False, **({"color": INK} | style))

    def rule(self, color=LINE, width=0.6):
        self.ax.plot([MARGIN, PAGE_W - MARGIN], [self.y, self.y], color=color, lw=width)

    def title(self, text):
        self.put(MARGIN, self.y, text, 17, weight="bold")
        self.y += 28

    def heading(self, text):
        self.need(75)  # 제목만 쪽 끝에 남지 않게 한다
        self.y += 9
        self.put(MARGIN, self.y, text, 11, weight="bold")
        self.y += 18

    def text(self, text, size=8.5):
        for line in wrap(text, WIDTH, size, self.font):
            self.need(size * 1.45)
            self.put(MARGIN, self.y, line, size)
            self.y += size * 1.45
        self.y += 2

    def table(self, columns, widths, rows, size=8):
        xs = [MARGIN + WIDTH * sum(widths[:i]) for i in range(len(widths))]
        split = lambda cells: [wrap(c, WIDTH * w - 6, size, self.font) for c, w in zip(cells, widths)]
        height = lambda cells: max(map(len, cells)) * size * 1.35 + 5

        def line(cells, **style):
            for x, lines in zip(xs, cells):
                for i, s in enumerate(lines):
                    self.put(x, self.y + 2 + i * size * 1.35, s, size, **style)
            self.y += height(cells)
            self.rule()

        head, body = split(columns), [split(r) for r in rows]
        self.need(height(head) + height(body[0]))
        line(head, color=MUTED)
        for cells in body:
            if self.y + height(cells) > BOTTOM:
                self.new_page()
                line(head, color=MUTED)
            line(cells)
        self.y += 5

    def opinion(self, text, size=9):
        lines = wrap(text, WIDTH - 16, size, self.font) if text else []
        if len(lines) > MAX_OPINION_LINES:
            lines = [*lines[:MAX_OPINION_LINES], f"(의견 {len(lines)}줄 중 {MAX_OPINION_LINES}줄만 실었다. 전문은 의견 파일에 있다.)"]
        height = max(80, len(lines) * size * 1.45 + 14)
        self.need(height)
        self.ax.plot([MARGIN, PAGE_W - MARGIN, PAGE_W - MARGIN, MARGIN, MARGIN],
                     [self.y, self.y, self.y + height, self.y + height, self.y], color=MUTED, lw=0.8)
        for i, s in enumerate(lines):
            self.put(MARGIN + 8, self.y + 6 + i * size * 1.45, s, size)
        self.y += height + 5

    def figure(self, channel, cells, height=175):
        self.need(height)
        left, below = MARGIN + 40, 24
        ax = self.figures[-1].add_axes(
            [left / PAGE_W, 1 - (self.y + height - below) / PAGE_H, (PAGE_W - MARGIN - left) / PAGE_W, (height - below - 22) / PAGE_H]
        )
        times = [r["time"] for r in cells]
        value = lambda key: [math.nan if r[key] is None else r[key] for r in cells]
        ax.errorbar(times, value("restored"), yerr=value("tolerance"), color=ORANGE, marker="s", ms=4, mfc="white", lw=1.2,
                    elinewidth=0.7, label="복원값(세로 막대: 허용 폭)")
        ax.plot(times, value("observed"), color=BLUE, marker="o", ms=4, lw=1.6, label="기록값")
        ticks = times[::-1][:: max(1, len(times) // 6)]
        ax.set_xticks(ticks, [f"{t:%m-%d %H시}" for t in ticks])
        ax.tick_params(labelsize=7.5, colors=MUTED, length=2)
        ax.set_ylabel(channel, fontsize=8, color=INK)
        ax.grid(axis="y", color=LINE, lw=0.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(LINE)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, fontsize=7.5, frameon=False, borderaxespad=0.2)
        self.y += height + 5


def draw(report, font):
    """blocks 를 순서대로 그린 쪽(Figure) 목록."""
    pages = _Pages(font)
    for kind, *args in report["blocks"]:
        getattr(pages, kind)(*args)
    for i, fig in enumerate(pages.figures, 1):
        fig.axes[0].text(PAGE_W / 2, 818, f"{report['sample_id']}  {i} / {len(pages.figures)}", fontsize=7.5, color=MUTED, ha="center")
    return pages.figures


def render_pdf(report):
    font = find_font()
    out = io.BytesIO()
    metadata = {"Title": f"검토 보고서 {report['sample_id']}"}
    metadata["CreationDate"] = None  # 생성 시각이 들어가면 같은 보고서의 바이트가 매번 달라진다
    with matplotlib.rc_context({"font.family": font, "pdf.fonttype": 42, "axes.unicode_minus": False}):
        with PdfPages(out, metadata=metadata) as pdf:
            for fig in draw(report, font):
                pdf.savefig(fig)
    return out.getvalue()


def read_opinion(path):
    """의견 파일을 읽기만 한다. 파일이 없으면 빈칸으로 두고 그 사실을 알린다."""
    try:
        return Path(path).read_text("utf-8-sig")
    except FileNotFoundError:
        print(f"의견 파일 {path} 이 없어 의견 칸을 비워 둔다", file=sys.stderr)
        return ""
    except UnicodeDecodeError:
        raise ReportError(f"의견 파일 {path} 은 UTF-8 텍스트여야 한다") from None


def export(sample_id, window=24, reveal=False, opinion_path=None):
    """PDF 와 CSV 를 outputs 에 쓰고 두 경로를 돌려준다."""
    report = compose(sample_id, window, reveal, read_opinion(opinion_path) if opinion_path else "")
    paths = data.OUTPUTS / f"5_report_{sample_id}.pdf", data.OUTPUTS / f"5_evidence_{sample_id}.csv"
    if opinion_path and Path(opinion_path).resolve() in [p.resolve() for p in paths]:
        raise ReportError("의견 파일이 내보낼 파일과 같다. 덮어쓰지 않도록 다른 이름을 써야 한다")
    contents = render_pdf(report), evidence_csv(report["evidence"])  # 둘 다 만든 뒤에 써서 한쪽만 바뀌지 않게 한다
    for path, content in zip(paths, contents):
        path.write_bytes(content)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m furnace.report", description="시료 하나의 검토 보고서(PDF)와 근거 CSV")
    parser.add_argument("sample_id", help="S201603010010 같은 시료 이름")
    parser.add_argument("--window", type=int, choices=WINDOWS, default=24, help="살필 구간(시간). 기본 24")
    parser.add_argument("--reveal", action="store_true", help="실측 Si 와 오차를 싣는다. 기본은 숨김")
    parser.add_argument("--opinion", metavar="파일", help="담당자가 쓴 의견(UTF-8 텍스트)")
    args = parser.parse_args(argv)
    try:
        paths = export(args.sample_id, args.window, args.reveal, args.opinion)
    except (store.BadQuery, store.NotFound, ReportError, OSError) as e:
        sys.exit(f"보고서를 내지 못했다: {e}")
    print(*paths, sep="\n")


if __name__ == "__main__":
    main()
