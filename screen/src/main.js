import { CURVE_HOURS, HOLD, LEAD, SCENES, USE, channelName, createRecord, flagText, noCases, outcome, pct, range, sensorSentence } from './data.js';
import { drawChart } from './chart.js';
import { GROUP, SI, createScene } from './scene.js';

const $ = (selector) => document.querySelector(selector);
const panel = $('#panel');
const list = $('#list');
const time = $('#time');
const play = $('#play');
const TAG_LIMIT = 4; // 이보다 많으면 팻말 하나로 묶는다
const ROW_LIMIT = 5;
const HIGH = 0.8;
const NAMES = { hgb: '기본 추정', ridge27: '비교 추정' };
const GROUPS = [
  ['용선', (id) => id === SI],
  ['위쪽 온도', (id) => id.startsWith('Tt')],
  ['가운데 온도', (id) => id.startsWith('Tp')],
  ['바닥 둘레', () => true],
];
const BACK = '<button type="button" class="back" data-key="back" data-go=""><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M12 4 6 10l6 6"/></svg>고로로</button>';
const FAILED = '기록을 불러오지 못했다. <button type="button" data-key="again" data-again>다시 불러오기</button>';

let record;
let scene;
// slot 은 시간 줄의 칸, index 는 그 칸까지 나온 마지막 시료, goal 은 다시 보기가 멈출 칸과 시료
const state = { slot: 1, index: 0, view: 'home', sensor: null, goal: null };
let timer = null;
let compared = null; // 실측이 없는 두 추정
let revealed = null; // 공개한 시료의 응답
let cases = null;
let casesOpen = false;
let asking = {}; // Si 화면의 요청마다 wait 나 fail. 다시 그려도 남는다
let trip = new AbortController(); // 지난 시각이나 지난 화면의 응답을 끊는다

const sample = () => record.samples[state.index];
const lastHour = () => state.slot - 1; // 한 시간 기록은 그 시간이 끝나야 들어온다
const atSample = () => record.slotOf(state.index) === state.slot;
const sceneNow = () => (atSample() ? Object.keys(SCENES).find((n) => SCENES[n].id === sample().id) : undefined);
const stamp = () => record.when(atSample() ? sample().minutes : state.slot * 60);
const hourStamp = (h) => record.when(h * 60).replace(' 00분', '');
const big = (s) => (s.verdict === '보류' ? '보류' : pct(s.estimate));
const reasonOf = (s) => s.hold_rules.map((rule) => HOLD[rule] ?? rule).join('<br>') || '보류 사유 없음';
const href = (id) => (id === SI ? 'si' : `sensor/${id}`);
const go = (hash) => { location.hash = hash; };

async function get(path, signal) {
  const response = await fetch(path, { signal, cache: 'no-store' });
  if (!response.ok) throw new Error(`${response.status} ${path}`);
  return response.json();
}
// 기다리는 사이 시각이나 화면이 바뀌면 답을 버린다
async function load(path, use, fail) {
  const { signal } = trip;
  try {
    const data = await get(path, signal);
    if (!signal.aborted) use(data);
  } catch (error) {
    if (signal.aborted) return;
    console.warn(error);
    fail();
  }
}

// 다시 그려도 쓰던 단추에 초점을 남긴다
function paint(html) {
  const key = panel.contains(document.activeElement) ? document.activeElement.dataset.key : null;
  panel.innerHTML = html;
  if (key) (panel.querySelector(`[data-key="${CSS.escape(key)}"]:enabled, [data-key="${CSS.escape(key)}"]:not(button)`) ?? panel.querySelector('h2')).focus({ preventScroll: true });
}
const title = (text) => `<h2 tabindex="-1" data-key="title">${text}</h2>`;
const ring = (level) => (level === 'use' ? '' : `<svg class="mark ${level}" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8"/><circle class="dot" cx="10" cy="10" r="3.5"/></svg>`);

function flagged() {
  const h = lastHour();
  const order = { hot: 0, caution: 1 };
  return record.channels.filter((id) => record.level(h, id) !== 'use')
    .sort((a, b) => order[record.level(h, a)] - order[record.level(h, b)]);
}
function groupText(ids) {
  const words = new Map();
  for (const id of ids) {
    const word = record.verdict(lastHour(), id);
    words.set(word, (words.get(word) ?? 0) + 1);
  }
  return [...(record.isStop(lastHour()) ? ['송풍 정지'] : []), ...[...words].map(([word, n]) => `${word} ${n}개`)].join(' · ');
}

const checkChannels = (s) => [...new Set([...s.hold_channels, ...s.review_channels])];

function oddRows() {
  const h = lastHour();
  const ids = flagged();
  if (record.isStop(h)) return `<button type="button" class="row all" data-key="more" data-list>${groupText(ids)}</button>`;
  const rows = ids.map((id) => ({ id, level: record.level(h, id), word: record.level(h, id) === 'hot' ? '이상 표시' : '주의', since: `${record.run(h, id)}시간째` }));
  for (const id of checkChannels(sample())) {
    const past = record.channels.includes(id) && !ids.includes(id) && record.lastMark(h, id);
    if (past) rows.push({ id, level: past.verdict === '주의' ? 'caution' : 'hot', word: past.verdict, since: `${past.ago}시간 전` });
  }
  if (!rows.length) return '<p>이상 표시 없음</p>';
  const held = (row) => sample().hold_channels.includes(row.id);
  rows.sort((x, y) => held(y) - held(x)); // 추정을 보류하게 한 센서가 '외 n개'에 묻히지 않게
  const rest = rows.length - ROW_LIMIT;
  return rows.slice(0, ROW_LIMIT).map((r) => `<button type="button" class="row" data-key="${r.id}" data-go="sensor/${r.id}">${ring(r.level)}<b>${r.id}</b><span>${r.word}</span><span>${r.since}</span></button>`).join('')
    + (rest > 0 ? `<button type="button" class="row all" data-key="more" data-list>외 ${rest}개</button>` : '');
}

function drawHome() {
  const s = sample();
  const age = atSample() ? 0 : state.slot * 60 - s.minutes;
  paint(`<div>
      ${title('이 시료의 용선 Si 추정')}
      <p class="quiet">${record.when(s.minutes)}${age > 1440 ? `, ${Math.floor(age / 1440)}일 전` : ''} 시료</p>
      <p class="big">${big(s)}</p>
      <p class="why">${reasonOf(s)}</p>
      <p class="quiet">${s.verdict === '보류' ? `기본 추정 ${pct(s.estimate)} · ` : ''}90% 구간 ${range(s)}</p>
      <button type="button" data-key="si" data-go="si">용선 Si 자세히</button>
    </div>
    <div class="odd"><h2>이번에 이상했던 센서</h2>${oddRows()}</div>`);
}

function drawSensor() {
  const id = state.sensor;
  const h = lastHour();
  const first = Math.max(0, h - CURVE_HOURS + 1);
  // 다시 보기 중에는 새 기록이 올 때까지 앞 시각의 화면을 둔다
  const notice = (text) => paint(`${BACK}${title(id)}<p class="quiet">${text}</p>`);
  if (panel.dataset.shown !== id) notice('기록을 불러오는 중');
  load(`/evidence?start=${record.iso(first)}&end=${record.iso(h)}&channel=${id}`, ({ rows }) => {
    const byHour = new Map(rows.map((row) => [record.hourOf(row.time), row]));
    const points = Array.from({ length: h - first + 1 }, (_, i) => ({
      observed: null, restored: null, tolerance: 0, flags: [], verdict: record.verdict(first + i, id), ...byHour.get(first + i), h: first + i,
    }));
    const row = points.at(-1);
    const why = [record.isStop(h) && '송풍 정지', flagText(row.flags)].filter(Boolean).join(', ');
    paint(`${BACK}
      <div>
        <div class="name">${title(id)}<p class="quiet">${hourStamp(h)} 기록</p></div>
        <p class="big">${row.verdict}</p>
        <p class="why">${sensorSentence(id, row, record.isStop(h))}</p>
        ${why ? `<p class="quiet">${why}</p>` : ''}
      </div>
      <div class="curve">
        <ul class="key">
          <li><svg viewBox="0 0 28 12" aria-hidden="true"><path class="observed" d="M0 6h28"/></svg>기록</li>
          ${points.some((p) => p.restored !== null)
    ? '<li><svg viewBox="0 0 28 12" aria-hidden="true"><path class="band" d="M0 0h28v12H0z"/><path class="restored" d="M0 6h28"/></svg>복원값과 허용 폭</li>'
    : '<li>복원값 없음</li>'}
          ${points.some((p) => p.verdict === '주의') ? '<li><svg viewBox="0 0 28 12" aria-hidden="true"><path class="caution" d="M0 6h28"/></svg>주의</li>' : ''}
          ${points.some((p) => p.verdict !== USE && p.verdict !== '주의') ? '<li><svg viewBox="0 0 28 12" aria-hidden="true"><path class="hot" d="M0 6h28"/></svg>대조 필요·판단 보류</li>' : ''}
        </ul>
        <div class="plot" data-key="plot" tabindex="0" role="slider" aria-label="${id} 기록 곡선, 앞 ${points.length}시간" aria-valuemin="0"><svg aria-hidden="true"></svg></div>
        <p class="readout"></p>
      </div>
      <button type="button" data-key="si" data-go="si">이 시각의 Si 추정</button>`);
    panel.dataset.shown = id;
    drawChart(panel.querySelector('.curve'), { id, points, hourStamp });
  }, () => {
    panel.dataset.shown = '';
    notice(FAILED);
  });
}

function estimateRows(data) {
  const ends = [...data.models.flatMap((m) => [m.low90, m.high90]), ...(revealed ? [revealed.si] : [])];
  const low = Math.min(0, ...ends);
  const high = Math.max(1.2, ...ends);
  const at = (v) => `${(((v - low) / (high - low)) * 100).toFixed(2)}%`;
  const step = high > 2 ? 0.8 : 0.4;
  const ticks = [];
  for (let k = Math.ceil(low / step); k * step <= high + 1e-9; k++) ticks.push(k * step);
  return data.models.map((m) => `<div class="si-row"><span>${NAMES[m.model]}</span><b>${pct(m.estimate)}</b>
      <span class="track" aria-hidden="true"><i class="bar" style="left:${at(m.low90)};right:calc(100% - ${at(m.high90)})"></i><i class="pin" style="left:${at(m.estimate)}"></i></span>
      <span>${revealed ? `오차 ${Math.abs(m.error).toFixed(3)} · <b>${outcome(m.error)}</b>` : `<span class="quiet">90% 구간 ${range(m)}</span>`}</span></div>`).join('')
    + (revealed
      ? `<div class="si-row"><span>실측</span><b>${pct(revealed.si)}</b>
        <span class="track" aria-hidden="true"><i class="pin real" style="left:${at(revealed.si)}"></i></span>
        <span>${revealed.si >= HIGH ? '<b>높은 Si</b>' : ''}</span></div>`
      : `<div class="si-row"><span>실측</span><button type="button" class="strong" data-key="reveal" data-reveal${asking.reveal === 'wait' ? ' disabled' : ''}>${asking.reveal === 'fail' ? '불러오지 못했다. 다시 공개' : '실측 공개'}</button></div>`)
    + `<div class="si-row scale quiet" aria-hidden="true"><span class="track">${ticks.map((v) => `<i style="left:${at(v)}">${v ? v.toFixed(1) : 0}%</i>`).join('')}</span></div>`;
}

function ask(name, path, use) {
  asking[name] = 'wait';
  load(path, (answer) => {
    asking[name] = '';
    use(answer);
  }, () => {
    asking[name] = 'fail';
    drawSi();
  });
}

function drawSi() {
  const s = sample();
  const data = revealed ?? compared;
  let why = reasonOf(s);
  const limit = data?.models[0].reason.match(/기준 ([\d.]+)%p/)?.[1];
  if (limit) why = why.replace(HOLD['모델 차이'], `두 추정의 차이 ${data.model_gap.toFixed(3)}%p, 기준 ${Number(limit).toFixed(3)}%p를 넘음`);
  const check = checkChannels(s).map((id) => (record.channels.includes(id)
    ? `<button type="button" data-key="${id}" data-go="sensor/${id}">${id}</button>`
    : `<span>${channelName(id)}</span>`)).join('');
  const { scores } = record;
  const n = (v) => v.toLocaleString('ko-KR');
  paint(`${BACK}
    <div>
      <div class="between"><div class="name">${title(SI)}<p class="quiet">${record.when(s.minutes)} 시료</p></div>
        <button type="button" data-key="prev" data-step="-1"${state.index === 0 ? ' disabled' : ''}>앞 시료</button>
        <button type="button" data-key="next" data-step="1"${state.index === record.samples.length - 1 ? ' disabled' : ''}>뒤 시료</button></div>
      <p class="big">${big(s)}${revealed ? ` <span class="after">기본 추정 ${outcome(revealed.models.find((m) => m.model === 'hgb').error)}</span>` : ''}</p>
      <p class="why">${why}</p>
    </div>
    <div>${data ? estimateRows(data) : `<p class="quiet">${asking.compared === 'fail' ? FAILED : '두 추정을 불러오는 중'}</p>`}
      <p class="quiet fine">실측과 0.20%p 이내면 맞음, 실측 0.8% 이상이면 높은 Si. 분석용 임시 기준.</p></div>
    ${check ? `<div class="check"><h3>함께 확인할 센서</h3>${check}</div>` : ''}
    <div><p>평가 ${n(scores.samples)}건 중 놓침 <b>${n(scores.missed)}건</b>. 늘 0.48%라고만 답하면 ${n(scores.baseline_missed)}건.</p>
      <p>높은 Si ${n(scores.high)}건 중 놓침 <b>${n(scores.high_missed)}건</b>. 보통 Si ${n(scores.usual)}건 중 놓침 <b>${n(scores.usual_missed)}건</b>.</p></div>
    <details${casesOpen ? ' open' : ''}><summary data-key="cases">비교용 사례</summary><div data-cases>${cases ?? `<p class="quiet">${asking.cases === 'fail' ? FAILED : '찾는 중'}</p>`}</div></details>`);
  panel.querySelector('details').addEventListener('toggle', (e) => {
    if (!e.target.isConnected) return;
    casesOpen = e.target.open;
    askCases();
  });
  if (!data && !asking.compared) ask('compared', `/comparisons?sample_id=${s.id}`, (answer) => { compared = answer; drawSi(); });
  askCases();
}

function askCases() {
  if (!casesOpen || cases || asking.cases) return;
  ask('cases', `/neighbors?sample_id=${sample().id}&window=24`, (answer) => {
    const rows = answer.cases.map((item) => `<li><span>${record.when(record.minutesOf(item.cand_sample_time))}</span><b>${pct(item.cand_si, 2)}</b></li>`).join('');
    cases = `<p class="quiet">비슷한 과거 시료의 실측. 추정의 근거로 쓰지 않음.</p>${rows ? `<ol>${rows}</ol>` : `<p>${noCases(answer)}</p>`}`;
    drawSi();
  });
}

function reveal() {
  ask('reveal', `/comparisons?sample_id=${sample().id}&reveal=true`, (answer) => {
    revealed = answer;
    drawSi();
    panel.querySelector('h2').focus({ preventScroll: true });
    const { error } = answer.models.find((m) => m.model === 'hgb');
    $('#say').textContent = `실측 ${pct(answer.si)}. 기본 추정 ${outcome(error)}, 오차 ${Math.abs(error).toFixed(3)}`;
  });
  drawSi();
}

function drawMarks() {
  const h = lastHour();
  const ids = flagged();
  const label = (id) => ({ text: `${id} · ${record.verdict(h, id)}`, level: record.level(h, id) });
  const tags = new Map([[SI, { text: SI }]]);
  if (record.isStop(h) || ids.length > TAG_LIMIT) tags.set(GROUP, { text: groupText(ids) });
  else for (const id of ids) tags.set(id, label(id));
  if (ids.includes(state.sensor)) tags.set(state.sensor, label(state.sensor));
  scene?.mark(new Map(ids.map((id) => [id, record.level(h, id)])), tags);

  const held = list.contains(document.activeElement) ? document.activeElement.dataset.go : null;
  const left = new Set([SI, ...record.channels]);
  list.innerHTML = GROUPS.map(([name, belongs]) => {
    const own = [...left].filter(belongs);
    for (const id of own) left.delete(id);
    return `<h3>${name}</h3><div>${own.map((id) => {
      const level = id === SI ? 'use' : record.level(h, id);
      return `<button type="button" data-go="${href(id)}">${ring(level)}${id}${level === 'use' ? '' : ` <span>${record.verdict(h, id)}</span>`}</button>`;
    }).join('')}</div>`;
  }).join('');
  if (held) list.querySelector(`[data-go="${held}"]`)?.focus();
}

// 시각이나 화면이 바뀔 때마다 부른다
function refresh() {
  trip.abort();
  trip = new AbortController();
  asking = {};
  drawMarks();
  ({ home: drawHome, sensor: drawSensor, si: drawSi })[state.view]();
  const text = stamp();
  time.value = state.slot;
  time.setAttribute('aria-valuetext', text);
  $('#clock').textContent = text;
  const number = sceneNow();
  for (const button of document.querySelectorAll('[data-scene]')) button.setAttribute('aria-pressed', button.dataset.scene === number);
}
// 시각이 바뀌면 공개한 실측도 버린다
function moveTo(slot, index = record.sampleAt(slot)) {
  Object.assign(state, { slot, index });
  revealed = compared = cases = null;
  casesOpen = false;
  refresh();
}

function pause() {
  clearInterval(timer);
  timer = null;
  play.textContent = state.goal === null ? '다시 보기' : '이어 보기';
}
function jump(slot, index) {
  state.goal = null;
  pause();
  moveTo(slot, index);
  $('#say').textContent = `${stamp()}. ${big(sample())}`;
}
function replay() {
  if (timer) {
    pause();
    return;
  }
  // 한 시간에 시료가 둘이면 멈출 칸에서 보던 시료로 돌아온다
  const step = (slot) => moveTo(slot, slot === state.goal.slot ? state.goal.index : undefined);
  if (state.goal === null) {
    const lead = SCENES[sceneNow()]?.lead ?? LEAD;
    state.goal = { slot: state.slot, index: state.index };
    step(Math.max(Number(time.min), state.slot - lead));
  }
  play.textContent = '멈춤';
  timer = setInterval(() => {
    if (state.slot < state.goal.slot) step(state.slot + 1);
    if (state.slot < state.goal.slot) return;
    state.goal = null;
    pause();
  }, state.goal.slot - state.slot > 6 ? 450 : 900);
}

function route() {
  let hash = '';
  try {
    hash = decodeURIComponent(location.hash.slice(1));
  } catch { /* 풀 수 없는 주소는 첫 화면으로 연다 */ }
  const [view, id] = hash.split('/');
  state.sensor = view === 'sensor' && record.channels.includes(id) ? id : null;
  state.view = state.sensor ? 'sensor' : view === 'si' ? 'si' : 'home';
  document.body.dataset.view = state.view;
  panel.dataset.shown = '';
  panel.scrollTop = 0;
  if (list.popover && list.matches(':popover-open')) list.hidePopover();
  refresh();
  scene?.focus(state.sensor ?? (state.view === 'si' ? SI : null));
}

function showList() {
  if (list.popover) list.showPopover();
  list.querySelector('button').focus();
}
// 3D 가 안 되면 목록이 그림 자리를 대신한다
function flatten() {
  scene?.stop();
  scene = null;
  $('#view').replaceChildren();
  $('#tags').replaceChildren();
  list.removeAttribute('popover');
  document.body.classList.add('flat');
}
function openScene() {
  try {
    scene = createScene($('#view'), $('#tags'), panel, { mood: MOOD, corner: $('#open-list'), onPick: (id) => (id === GROUP ? showList() : go(href(id))) });
    scene.canvas.addEventListener('webglcontextlost', flatten);
  } catch (error) {
    console.info('3D 없이 연다', error.message);
    flatten();
  }
}

document.addEventListener('click', (e) => {
  const button = e.target.closest?.('button');
  if (!button) return;
  if ('again' in button.dataset) {
    (record ? refresh : start)();
    return;
  }
  if (!record) return;
  const { go: to, step, scene: number } = button.dataset;
  if (to !== undefined) go(to);
  else if ('list' in button.dataset) showList();
  else if ('reveal' in button.dataset) reveal();
  else if (step) {
    const index = state.index + Number(step);
    jump(record.slotOf(index), index);
  } else if (number) {
    const index = record.samples.findIndex((s) => s.id === SCENES[number].id);
    jump(record.slotOf(index), index);
    go('');
  }
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && record && state.view !== 'home' && !(list.popover && list.matches(':popover-open'))) go('');
});
play.addEventListener('click', replay);
time.addEventListener('input', () => jump(Number(time.value)));

async function start() {
  panel.innerHTML = '<p class="quiet">기록을 불러오는 중</p>';
  try {
    record = createRecord(await get('/screen'));
  } catch (error) {
    console.warn(error);
    panel.innerHTML = `<p class="quiet">${FAILED}</p>`;
    return;
  }
  const first = record.samples.findIndex((s) => s.id === SCENES[1].id);
  Object.assign(state, { index: first, slot: record.slotOf(first) });
  time.min = record.slotOf(0);
  time.max = record.hours;
  time.disabled = play.disabled = false;
  openScene();
  route();
  addEventListener('hashchange', () => {
    route();
    panel.querySelector('h2').focus({ preventScroll: true });
  });
}
start();
