import test from 'node:test';
import assert from 'node:assert/strict';
import { createRecord, noCases, outcome, sensorSentence } from '../src/data.js';

const record = createRecord({
  start: '2015-01-01T00:00:00', hours: 48, channels: ['Tp3', 'Tp4'], verdicts: ['주의', '대조 필요', '판단 보류'],
  cells: [[3, 1, 0], [4, 1, 2], [5, 1, 1], [6, 1, 1], [7, 1, 1]], stops: [3], scores: {},
  samples: [{ id: 'a', time: '2015-01-01T05:10:00' }, { id: 'b', time: '2015-01-01T05:50:00' }, { id: 'c', time: '2015-01-02T00:10:00' }],
});

test('이어진 시간은 그 시각까지만 센다', () => {
  assert.equal(record.run(5, 'Tp4'), 2);
  assert.equal(record.run(7, 'Tp4'), 4);
  assert.equal(record.run(7, 'Tp3'), 0);
});
test('이상 표시가 이어지면 판정 낱말이 바뀌어도 한 묶음으로 센다', () => {
  assert.equal(record.verdict(4, 'Tp4'), '판단 보류');
  assert.equal(record.verdict(5, 'Tp4'), '대조 필요');
  assert.equal(record.run(5, 'Tp4'), 2);
  assert.equal(record.run(3, 'Tp4'), 1); // 주의는 따로 센다
});
test('시료는 나온 뒤에만 잡힌다', () => {
  assert.equal(record.sampleAt(4), -1);
  assert.equal(record.sampleAt(5), 1);
  assert.equal(record.sampleAt(23), 1);
  assert.equal(record.sampleAt(24), 2);
});
test('시각은 연도 없이 쓴다', () => {
  assert.equal(record.when(record.samples[2].minutes), '2일째 00시 10분');
  assert.equal(record.when(-60), '평가 전');
});
test('차이가 딱 0.20이면 맞음이다', () => {
  assert.equal(outcome(0.68 - 0.48), '맞음');
  assert.equal(outcome(-0.2001), '놓침');
});
test('마지막 표식은 이전 기록에서 찾는다', () => {
  assert.deepEqual(record.lastMark(9, 'Tp4'), { ago: 2, verdict: '대조 필요' });
  assert.equal(record.lastMark(9, 'Tp3'), null);
});
test('조사는 숫자를 읽은 소리를 따른다', () => {
  const said = (observed, restored) => sensorSentence('Pc', { verdict: '대조 필요', observed, restored });
  assert.equal(said(2.83, 2.91), '2.83으로 기록됐다. 다른 센서로 낸 값은 2.91이다.');
  assert.equal(said(2.88, 2.95), '2.88로 기록됐다. 다른 센서로 낸 값은 2.95다.');
});
test('복원값이 없으면 없다고 쓴다', () => {
  assert.match(sensorSentence('Tp4', { verdict: '판단 보류', observed: 3314.4, restored: null }), /3,314°C로 기록됐다\. 대조할 복원값이 없다/);
});
test('복원값이 없을 때는 판정 사유대로 쓴다', () => {
  const said = (reason) => sensorSentence('Tt2', { verdict: '대조 필요', observed: 120, restored: null, reason }, false);
  assert.equal(said('나올 수 없는 값. 다른 채널로 낸 추정과도 허용 폭의 3.2배 차이가 나 대조가 필요하다.'), '120°C로 기록됐다. 다른 센서로 낸 추정과 허용 폭의 3.2배 차이가 난다.');
  assert.equal(said('같은 시각에 벗어난 채널이 1개로 기준 3개보다 적어 대조가 필요하다.'), '120°C로 기록됐다. 같은 때 벗어난 센서가 1개로 기준 3개보다 적다.');
  assert.equal(said('측정이 멈춘 것인지 대조가 필요하다.'), '120°C로 기록됐다. 같은 값이 이어져 측정이 멈췄는지 대조해야 한다.');
  assert.equal(said('복원값도 없어(직전값보다 낫지 않음) 판단을 보류한다.'), '120°C로 기록됐다. 대조할 복원값이 없다.');
});
test('찾지 않은 것과 찾았지만 없는 것을 나눠 쓴다', () => {
  assert.equal(noCases({ searched: false, note: '유사 사례를 찾아 둔 시료가 아니다' }), '찾아 둔 사례 없음');
  assert.equal(noCases({ searched: true, note: '' }), '찾았지만 비슷한 사례 없음');
  assert.equal(noCases({ searched: true, note: '거리 상한 0.87 안의 사례가 0건이다' }), '찾았지만 비슷한 사례 없음. 거리 상한 0.87 안의 사례가 0건이다.');
});
