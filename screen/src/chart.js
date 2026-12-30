// 센서 하나의 기록 곡선. 기록이 빈 시각에서는 선을 끊는다.
import { USE, amount, isTemperature } from './data.js';

const LIMIT = 1500;
const PAD = { top: 14, right: 14, bottom: 30, left: 66 };

function niceTicks(low, high) {
  const raw = (high - low) / 4;
  const unit = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((n) => n * unit).find((n) => n >= raw);
  const ticks = [];
  for (let v = Math.ceil(low / step) * step; v <= high; v += step) ticks.push(v || 0); // -0 을 0 으로
  return { ticks, digits: Math.max(0, -Math.floor(Math.log10(step))) };
}

// points: 시간순 [{ h, observed, restored, tolerance, verdict }]. 빈 시각은 observed 가 null 이다.
export function drawChart(host, { id, points, hourStamp }) {
  const svg = host.querySelector('.plot svg');
  const readout = host.querySelector('.readout');
  const at = host.querySelector('.plot');
  const last = points.length - 1;
  let cursor = last;
  let x;
  let y;

  function render() {
    const w = at.clientWidth;
    const h = at.clientHeight;
    if (!w || !h) return;
    const values = points.flatMap((p) => [
      p.observed,
      ...(p.restored === null ? [] : [p.restored - p.tolerance, p.restored + p.tolerance]),
    ]).filter((v) => v !== null);
    let low = Math.min(...values);
    let high = Math.max(...values);
    if (!values.length) [low, high] = [0, 1];
    const limit = isTemperature(id) && high > LIMIT * 0.8;
    if (limit) high = Math.max(high, LIMIT * 1.05);
    const room = (high - low || Math.abs(high) || 1) * 0.06;
    low -= room;
    high += room;
    const right = w - PAD.right;
    const floor = h - PAD.bottom;
    x = (i) => PAD.left + ((right - PAD.left) * i) / Math.max(last, 1);
    y = (v) => floor - ((floor - PAD.top) * (v - low)) / (high - low);

    const path = (from, to, value) => {
      let d = '';
      let pen = false;
      for (let i = from; i <= to; i++) {
        const v = value(points[i]);
        if (v !== null) d += `${pen ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`;
        pen = v !== null;
      }
      return d;
    };
    const runs = (test) => {
      const found = [];
      for (let i = 0; i <= last; i++) {
        if (!test(points[i])) continue;
        const from = i;
        while (i < last && test(points[i + 1])) i++;
        found.push([from, i]);
      }
      return found;
    };
    // 한 시간짜리는 선이 되지 않으므로 점으로 찍는다
    const stroke = (name, test, value) => runs((p) => test(p) && value(p) !== null).map(([a, b]) => (a === b
      ? `<circle class="${name} dot" cx="${x(a)}" cy="${y(value(points[a]))}" r="3"/>`
      : `<path class="${name}" d="${path(a, b, value)}"/>`)).join('');

    const { ticks, digits } = niceTicks(low, high);
    const grid = ticks.map((v) => `<line class="grid" x1="${PAD.left}" x2="${right}" y1="${y(v)}" y2="${y(v)}"/>
      <text x="${PAD.left - 10}" y="${y(v) + 5}" text-anchor="end">${v.toLocaleString('ko-KR', { minimumFractionDigits: digits, maximumFractionDigits: digits })}</text>`).join('');
    const every = Math.ceil(90 / (x(24) - x(0)));
    const days = points.map((p, i) => [p.h, i])
      .filter(([hour, i]) => hour % 24 === 0 && (hour / 24) % every === 0 && x(i) < right - 20)
      .map(([hour, i]) => `<line class="tick" x1="${x(i)}" x2="${x(i)}" y1="${floor}" y2="${floor + 5}"/>
        <text x="${x(i)}" y="${h - 6}" text-anchor="middle">${hour / 24 + 1}일째</text>`).join('');
    const bands = runs((p) => p.restored !== null).map(([a, b]) => {
      const edge = (sign) => Array.from({ length: b - a + 1 }, (_, k) => [a + k, points[a + k].restored + sign * points[a + k].tolerance]);
      const corners = [...edge(1), ...edge(-1).reverse()].map(([i, v]) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ');
      return a === b
        ? `<line class="band thin" x1="${x(a)}" x2="${x(a)}" y1="${y(edge(1)[0][1])}" y2="${y(edge(-1)[0][1])}"/>`
        : `<polygon class="band" points="${corners}"/>`;
    }).join('');

    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    svg.innerHTML = `${grid}${bands}<line class="axis" x1="${PAD.left}" x2="${right}" y1="${floor}" y2="${floor}"/>${days}
      ${limit ? `<line class="limit" x1="${PAD.left}" x2="${right}" y1="${y(LIMIT)}" y2="${y(LIMIT)}"/><text class="limit-name" x="${PAD.left + 8}" y="${y(LIMIT) - 8}">1,500°C</text>` : ''}
      ${stroke('restored', (p) => p.restored !== null, (p) => p.restored)}
      ${stroke('observed', () => true, (p) => p.observed)}
      ${stroke('caution', (p) => p.verdict === '주의', (p) => p.observed)}
      ${stroke('hot', (p) => p.verdict !== USE && p.verdict !== '주의', (p) => p.observed)}
      <g class="cursor"><line y1="${PAD.top}" y2="${floor}"/><circle r="5"/></g>`;
    point();
  }

  function point() {
    const p = points[cursor];
    const mark = svg.querySelector('.cursor');
    mark.querySelector('line').setAttribute('x1', x(cursor));
    mark.querySelector('line').setAttribute('x2', x(cursor));
    const dot = mark.querySelector('circle');
    dot.style.display = p.observed === null ? 'none' : '';
    if (p.observed !== null) {
      dot.setAttribute('cx', x(cursor));
      dot.setAttribute('cy', y(p.observed));
    }
    const text = [
      hourStamp(p.h),
      p.observed === null ? '기록 없음' : `기록 ${amount(id, p.observed)}`,
      p.restored === null ? '복원값 없음' : `복원값 ${amount(id, p.restored)} ±${amount(id, p.tolerance)}`,
      p.verdict,
    ].join(' · ');
    readout.textContent = text;
    at.setAttribute('aria-valuenow', cursor);
    at.setAttribute('aria-valuetext', text);
  }
  const go = (i) => {
    cursor = Math.min(last, Math.max(0, i));
    point();
  };

  at.setAttribute('aria-valuemax', last);
  at.onpointermove = (e) => go(Math.round(((e.clientX - at.getBoundingClientRect().left - x(0)) / (x(last) - x(0) || 1)) * last));
  at.onpointerleave = () => go(last);
  at.onkeydown = (e) => {
    const to = { ArrowLeft: cursor - 1, ArrowRight: cursor + 1, PageDown: cursor - 24, PageUp: cursor + 24, Home: 0, End: last }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    go(to);
  };
  new ResizeObserver(render).observe(at);
  render();
}
