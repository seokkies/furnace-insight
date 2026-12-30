// 화면 낱말과 시각 계산. 화면 요소는 다루지 않는다.
const HOUR = 36e5;
export const USE = '사용';
export const SCENES = {
  1: { id: 'S201603010010', lead: 4 },
  2: { id: 'S201512301115', lead: 4 },
};
export const LEAD = 24; // 장면이 아닌 시각에서 다시 볼 때 되돌아가는 시간
export const CURVE_HOURS = 168;

export const HOLD = {
  '모델 차이': '두 추정의 차이가 기준을 넘음',
  '채널 판단 보류': '판단 보류 센서가 입력에 들어감',
  '추정 음수': '추정이 0%보다 낮음',
};
const FLAG = {
  missing: '기록이 비어 있음',
  duplicate_time: '같은 시각 기록이 둘 이상',
  physical: '나올 수 없는 값',
  over_1500: '1,500°C를 넘음',
  out_of_range: '평소 범위를 벗어남',
  local: '직전 기록에서 크게 벗어남',
  jump: '1시간 사이 크게 변함',
  stuck: '같은 값이 오래 이어짐',
};

export const pct = (v, digits = 3) => `${v.toFixed(digits)}%`;
export const range = (m) => `${m.low90.toFixed(2)}~${m.high90.toFixed(2)}%`;
export const isTemperature = (id) => /^T[tp]\d/.test(id);
export const channelName = (id) => (id === 'R' ? '광석·코크스 비율' : id);
export const amount = (id, v) => {
  const digits = Math.abs(v) >= 100 ? 0 : 2;
  const text = v.toLocaleString('ko-KR', { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return isTemperature(id) ? `${text}°C` : text;
};
// 0.68 - 0.48 같은 차이가 소수점 오차로 0.20을 넘지 않게 자른다
export const outcome = (error) => (Math.round(Math.abs(error) * 1e10) / 1e10 > 0.2 ? '놓침' : '맞음');

export function createRecord(raw) {
  const start = Date.parse(`${raw.start}Z`);
  const marks = new Map(); // 시간번호 → Map(센서, 판정번호)
  for (const [h, c, v] of raw.cells) {
    if (!marks.has(h)) marks.set(h, new Map());
    marks.get(h).set(raw.channels[c], v);
  }
  const stops = new Set(raw.stops);
  const samples = raw.samples.map((s) => ({ ...s, minutes: (Date.parse(`${s.time}Z`) - start) / 6e4 }));
  const level = (h, id) => {
    const v = marks.get(h)?.get(id);
    return v === undefined ? 'use' : v > 0 ? 'hot' : 'caution';
  };
  const self = {
    channels: raw.channels,
    hours: raw.hours,
    scores: raw.scores,
    samples,
    level,
    isStop: (h) => stops.has(h),
    verdict: (h, id) => raw.verdicts[marks.get(h)?.get(id)] ?? USE,
    // 같은 세기의 표식이 h 까지 이어진 시간. h 뒤는 보지 않는다.
    run(h, id) {
      const now = level(h, id);
      let n = 0;
      while (now !== 'use' && level(h - n, id) === now) n++;
      return n;
    },
    // h 이전 이레 안에서 마지막으로 표식이 붙은 때
    lastMark(h, id) {
      for (let ago = 0; ago < CURVE_HOURS && h - ago >= 0; ago++) {
        if (level(h - ago, id) !== 'use') return { ago, verdict: self.verdict(h - ago, id) };
      }
      return null;
    },
    // 시간 칸 slot 이 끝나기 전에 나온 마지막 시료
    sampleAt(slot) {
      let lo = 0;
      let hi = samples.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (samples[mid].minutes < (slot + 1) * 60) lo = mid + 1;
        else hi = mid;
      }
      return lo - 1;
    },
    slotOf: (i) => Math.floor(samples[i].minutes / 60),
    iso: (h) => new Date(start + h * HOUR).toISOString().slice(0, 19),
    minutesOf: (iso) => (Date.parse(`${iso}Z`) - start) / 6e4,
    hourOf: (iso) => Math.round(self.minutesOf(iso) / 60),
    day: (minutes) => Math.floor(minutes / 1440) + 1,
    clock(minutes) {
      const m = ((minutes % 1440) + 1440) % 1440;
      return `${String(Math.floor(m / 60)).padStart(2, '0')}시 ${String(m % 60).padStart(2, '0')}분`;
    },
    when: (minutes) => (minutes < 0 ? '평가 전' : `${self.day(minutes)}일째 ${self.clock(minutes)}`),
  };
  return self;
}

// 조사는 숫자를 읽은 소리에 맞춘다. °C 는 "도"로 읽는다.
const ending = (text) => (text.endsWith('°C') ? '' : text.at(-1));
const asRecorded = (text) => text + (/[036]/.test(ending(text)) ? '으로' : '로');
const asIs = (text) => text + (/[013678]/.test(ending(text)) ? '이다' : '다');

// 복원값이 없는 칸은 판정 사유에서 까닭을 읽는다
function withoutRestored(reason = '') {
  const ratio = reason.match(/허용 폭의 ([\d.]+)배/);
  if (ratio) return `다른 센서로 낸 추정과 허용 폭의 ${ratio[1]}배 차이가 난다.`;
  const few = reason.match(/벗어난 채널이 (\d+)개로 기준 (\d+)개보다 적어/);
  if (few) return `같은 때 벗어난 센서가 ${few[1]}개로 기준 ${few[2]}개보다 적다.`;
  if (reason.includes('측정이 멈춘 것인지')) return '같은 값이 이어져 측정이 멈췄는지 대조해야 한다.';
  return '대조할 복원값이 없다.';
}

export function sensorSentence(id, row, stop) {
  if (row.verdict === USE) return '이상 표시 없음. 정상 보증은 아님.';
  const seen = row.observed === null ? '기록이 비어 있다.' : `${asRecorded(amount(id, row.observed))} 기록됐다.`;
  if (row.verdict === '주의') return `${seen} ${stop ? '송풍이 멈춘 때다.' : '여러 센서가 함께 변했다.'}`;
  return row.restored === null
    ? `${seen} ${withoutRestored(row.reason)}`
    : `${seen} 다른 센서로 낸 값은 ${asIs(amount(id, row.restored))}.`;
}
export const noCases = ({ searched, note }) => (searched ? `찾았지만 비슷한 사례 없음${note ? `. ${note}.` : ''}` : '찾아 둔 사례 없음');
export const flagText = (flags) => flags.map((f) => FLAG[f] ?? f).join(', ');
