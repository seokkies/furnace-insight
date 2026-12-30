import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

// near, rise 는 다가갔을 때 센서에서 떨어지는 거리와 높이다
const VIEW = { pos: [8.2, 9, 20.9], target: [0, 4.2, 0], fov: 34, near: 5.5, rise: 1.6, time: 900 };
const FIT = 0.95; // 고로와 바닥 고리가 잘리지 않는 최소 가로세로 비
// 모양과 배치는 하나다. 재질과 조명만 여기서 바꾼다.
const MOODS = {
  paper: { bg: 0xf3efe4, ink: 0x26343b, idle: 0x26343b, hot: 0xb8330f, caution: 0xa06a12, si: 0x26343b },
  night: { bg: 0x0d0b0a, ink: 0xe9dccb, idle: 0xa39a90, hot: 0xff6a3d, caution: 0xd9a441, si: 0xff5a1f },
};
const PROFILE = [[1.85, 0], [1.85, 0.35], [1.55, 0.35], [1.55, 2], [2.25, 3.3], [2.25, 4], [1.1, 8.3], [1.1, 9], [0.65, 9.65], [0.65, 10]];
const BANDS = [1.1, 3.55, 4.77, 6.24, 7.7, 8.58];
const FLOOR = ['Fb', 'Ph', 'Pc', 'Fo', 'Th', 'Tc', 'dP', 'dPu', 'dPl', 'Pt', 'CO2', 'H2'];
const RING = 0.34;
const DRAG = 5; // 이보다 많이 움직이면 누른 것이 아니라 돌린 것이다
export const SI = '용선 Si';
export const GROUP = '묶음';

const polar = (r, y, deg) => new THREE.Vector3(r * Math.sin((deg * Math.PI) / 180), y, r * Math.cos((deg * Math.PI) / 180));
const radiusAt = (y) => {
  for (let i = 1; i < PROFILE.length; i++) {
    const [r0, y0] = PROFILE[i - 1];
    const [r1, y1] = PROFILE[i];
    if (y1 > y0 && y >= y0 && y <= y1) return r0 + ((r1 - r0) * (y - y0)) / (y1 - y0);
  }
  return 1;
};
// 임시 배치다. 원본에는 센서 위치가 없다.
const SPOTS = new Map([
  ...[1, 2, 3, 4].map((i) => [`Tt${i}`, polar(radiusAt(8.65) + 0.12, 8.65, 90 * (i - 1))]),
  ...Array.from({ length: 10 }, (_, k) => [`Tp${k + 1}`, polar(radiusAt(3.65) + 0.12, 3.65, 36 * (k - 3))]),
  ...FLOOR.map((id, i) => [id, polar(4.5, 0.42, 30 * i)]),
  [SI, polar(3.1, 0.25, 45)],
]);
const CROWN = new THREE.Vector3(0, 9.3, 0); // 묶음 팻말 자리

export function createScene(view, tagLayer, panel, { mood, onPick, corner }) {
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const c = MOODS[mood];
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = mood === 'night';
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const canvas = renderer.domElement;
  canvas.setAttribute('aria-hidden', 'true');
  view.append(canvas);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(c.bg);
  const camera = new THREE.PerspectiveCamera(VIEW.fov, 1, 0.1, 200);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = !still.matches;
  controls.enablePan = false;
  controls.minDistance = 4;
  controls.maxDistance = 60;
  controls.maxPolarAngle = 1.54;

  const marks = new Map();
  const hits = [];
  let dirty = true;

  const lathe = (grow) => new THREE.LatheGeometry(PROFILE.map(([r, y]) => new THREE.Vector2(r + grow, y)), 96);
  const flat = (color, o = {}) => new THREE.MeshBasicMaterial({ color, toneMapped: false, fog: false, ...o });
  const add = (geometry, material, p, shadow = false) => {
    const mesh = new THREE.Mesh(geometry, material);
    if (p) mesh.position.copy(p);
    mesh.castShadow = mesh.receiveShadow = shadow;
    scene.add(mesh);
    return mesh;
  };
  const line = (points, opacity = 1) => scene.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineBasicMaterial({ color: c.ink, transparent: true, opacity, toneMapped: false }),
  ));
  const circle = (r, y, opacity) => line(Array.from({ length: 129 }, (_, i) => polar(r, y, (i * 360) / 128)), opacity);

  const SHELL = {
    paper() {
      add(lathe(0), flat(c.bg, { polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 2, side: THREE.DoubleSide }));
      add(lathe(0.035), flat(c.ink, { side: THREE.BackSide }));
      for (let a = 0; a < 360; a += 15) line(PROFILE.map(([r, y]) => polar(r + 0.004, y, a)), 0.22);
      for (const [r, y] of PROFILE) circle(r + 0.006, y, 0.8);
      for (const y of BANDS) for (const d of [-0.05, 0.05]) circle(radiusAt(y) + 0.02, y + d);
      for (const r of [3.4, 4.5, 5.6]) circle(r, 0, 0.25);
    },
    night() {
      scene.fog = new THREE.Fog(c.bg, 30, 60);
      scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
      scene.environmentIntensity = 0.35;
      const steel = new THREE.MeshStandardMaterial({ color: 0x6a645e, metalness: 0.7, roughness: 0.5, side: THREE.DoubleSide });
      add(lathe(0), steel, null, true);
      for (const y of BANDS) add(new THREE.TorusGeometry(radiusAt(y) + 0.03, 0.07, 12, 96), steel, new THREE.Vector3(0, y, 0), true).rotation.x = Math.PI / 2;
      add(new THREE.CircleGeometry(60, 96), new THREE.MeshStandardMaterial({ color: 0x2a2522, roughness: 0.65, metalness: 0.2 }), null, true).rotation.x = -Math.PI / 2;
      const key = new THREE.SpotLight(0xffd9b0, 1800, 60, 0.42, 0.7);
      key.position.set(-11, 17, 9);
      key.castShadow = true;
      key.shadow.mapSize.set(2048, 2048);
      key.shadow.bias = -0.0005;
      const rim = new THREE.SpotLight(0x9fb4c8, 900, 60, 0.5, 0.8);
      rim.position.set(10, 12, -12);
      const pour = new THREE.PointLight(c.si, 45, 12);
      pour.position.copy(polar(3.2, 0.9, 45));
      scene.add(key, rim, pour);
    },
  };

  // 색에만 기대지 않게 테두리로도 가른다. dashes 가 1이면 이어진 고리다.
  const halo = (color, dashes) => {
    const group = new THREE.Group();
    const step = (Math.PI * 2) / dashes;
    const length = dashes === 1 ? step : step * 0.6;
    for (let i = 0; i < dashes; i++) {
      group.add(new THREE.Mesh(new THREE.RingGeometry(RING - 0.05, RING, dashes === 1 ? 48 : 8, 1, i * step, length), flat(color, { side: THREE.DoubleSide })));
    }
    group.visible = false;
    return group;
  };

  SHELL[mood]();
  for (const [id, p] of SPOTS) {
    if (FLOOR.includes(id)) {
      const material = mood === 'night' ? new THREE.MeshStandardMaterial({ color: 0x6a645e, metalness: 0.6, roughness: 0.5 }) : flat(c.bg);
      const post = add(new THREE.CylinderGeometry(0.2, 0.2, 0.34, 24), material, p.clone().setY(0.17), true);
      if (mood === 'paper') {
        post.add(new THREE.LineSegments(new THREE.EdgesGeometry(post.geometry, 30), new THREE.LineBasicMaterial({ color: c.ink, toneMapped: false })));
        add(new THREE.CylinderGeometry(0.215, 0.215, 0.34, 24, 1, true), flat(c.ink, { side: THREE.BackSide }), post.position);
      }
    }
    if (id === SI) {
      add(new THREE.BoxGeometry(0.34, 0.1, 2.6), flat(c.si), polar(3, 0.06, 45)).rotation.y = Math.PI / 4;
    } else {
      const dot = add(new THREE.SphereGeometry(0.075, 24, 16), flat(c.idle), p);
      const face = new THREE.Group();
      const hot = halo(c.hot, 1);
      const caution = halo(c.caution, 9);
      face.add(hot, caution);
      face.position.copy(p);
      scene.add(face);
      marks.set(id, { dot, face, hot, caution });
    }
    const hit = add(new THREE.SphereGeometry(id === SI ? 0.8 : 0.34, 12, 8), new THREE.MeshBasicMaterial(), p);
    hit.visible = false; // 그리지 않아도 광선에는 잡힌다
    hit.userData.id = id;
    hits.push(hit);
  }

  let free = 1; // 패널에 가리지 않은 폭
  let shift = 0;
  let focused = null;
  let fly = null;
  function pose() {
    if (focused) {
      const p = SPOTS.get(focused);
      const out = p.clone().setY(0).normalize();
      return { pos: p.clone().addScaledVector(out, VIEW.near).setY(p.y + VIEW.rise), target: p.clone() };
    }
    const target = new THREE.Vector3(...VIEW.target);
    const spread = Math.max(1, (FIT * view.clientHeight) / free);
    return { pos: new THREE.Vector3(...VIEW.pos).sub(target).multiplyScalar(spread).add(target), target };
  }
  function setShift(px) {
    shift = px;
    camera.setViewOffset(view.clientWidth, view.clientHeight, px, 0, view.clientWidth, view.clientHeight);
  }
  function settle() {
    if (fly) setShift(fly.s1);
    fly = null;
  }
  // 패널 폭은 화면마다 다르다. 가린 만큼 그림을 왼쪽으로 민다.
  function move(instantly) {
    const a = view.getBoundingClientRect();
    const b = panel.getBoundingClientRect();
    const covered = b.top < a.bottom - 1 && b.left > a.left + 1 ? Math.max(a.right - b.left, 0) : 0;
    free = a.width - covered;
    const { pos, target } = pose();
    if (still.matches || instantly) {
      fly = null;
      camera.position.copy(pos);
      controls.target.copy(target);
      setShift(covered / 2);
      dirty = true;
      return;
    }
    // 고로를 뚫고 지나가지 않게 세로축 둘레로 돈다
    const from = new THREE.Cylindrical().setFromVector3(camera.position);
    const to = new THREE.Cylindrical().setFromVector3(pos);
    const turn = THREE.MathUtils.euclideanModulo(to.theta - from.theta + Math.PI, Math.PI * 2) - Math.PI;
    fly = { began: performance.now(), from, to, turn, t0: controls.target.clone(), target, s0: shift, s1: covered / 2 };
  }
  new ResizeObserver(() => {
    const { clientWidth: w, clientHeight: h } = view;
    if (!w || !h) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    move(true);
  }).observe(view);

  const ray = new THREE.Raycaster();
  const block = new THREE.Mesh(lathe(0), new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
  const seen = (p) => {
    const way = p.clone().sub(camera.position);
    const length = way.length();
    ray.set(camera.position, way.normalize());
    return !ray.intersectObject(block).some((hit) => hit.distance < length - 0.2);
  };
  function pick(e) {
    const box = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - box.left) / box.width) * 2 - 1, 1 - ((e.clientY - box.top) / box.height) * 2), camera);
    const id = ray.intersectObjects(hits)[0]?.object.userData.id;
    return id && seen(SPOTS.get(id)) ? id : null;
  }

  let down = null;
  let over = null;
  const hover = (id) => {
    if (id !== over) dirty = true;
    over = id;
    canvas.style.cursor = id ? 'pointer' : 'grab';
  };
  canvas.addEventListener('pointerdown', (e) => {
    down = { x: e.clientX, y: e.clientY, far: false };
    settle();
  });
  canvas.addEventListener('pointermove', (e) => {
    if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) >= DRAG) down.far = true;
    hover(e.buttons ? null : pick(e));
  });
  canvas.addEventListener('pointerup', (e) => {
    const id = down && !down.far && pick(e);
    down = null;
    if (id) onPick(id);
  });
  canvas.addEventListener('pointerleave', () => hover(null));
  canvas.addEventListener('wheel', settle, { passive: true });
  controls.addEventListener('change', () => { dirty = true; });

  let labels = new Map();
  const nodes = new Map();
  function node(id) {
    if (!nodes.has(id)) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'tag';
      button.addEventListener('click', () => onPick(id));
      const lead = document.createElement('i');
      lead.className = 'lead';
      tagLayer.append(lead, button);
      nodes.set(id, { button, lead });
    }
    return nodes.get(id);
  }
  // 팻말은 고리 밖에 두고 짧은 선으로 잇는다. 겹치면 위로 민다.
  function placeTags() {
    const height = view.clientHeight;
    const want = new Map(labels);
    if (focused && !want.has(focused)) want.set(focused, { text: focused });
    if (over && !want.has(over)) want.set(over, { text: over, passing: true });
    for (const [id, { button, lead }] of nodes) if (!want.has(id)) button.hidden = lead.hidden = true;
    const taken = [];
    for (const [id, label] of want) {
      const { button, lead } = node(id);
      const p = SPOTS.get(id) ?? CROWN;
      const v = p.clone().project(camera);
      const x = ((v.x + 1) / 2) * view.clientWidth;
      const y = ((1 - v.y) / 2) * height;
      const shown = v.z < 1 && x > 0 && x < free && y > 0 && y < height && (p === CROWN || seen(p));
      button.hidden = lead.hidden = !shown;
      if (!shown) continue;
      if (button.textContent !== label.text) button.textContent = label.text;
      button.dataset.level = label.level ?? '';
      button.classList.toggle('passing', !!label.passing);
      button.tabIndex = label.passing ? -1 : 0;
      button.ariaHidden = label.passing ? 'true' : null;
      const scale = height / (2 * Math.tan((VIEW.fov * Math.PI) / 360) * camera.position.distanceTo(p));
      const edge = (p === CROWN ? 0.9 : label.level ? RING : 0.16) * scale * 0.71;
      const { offsetWidth: w, offsetHeight: h } = button;
      const side = x + edge + 20 + w > free - 8 ? -1 : 1;
      let left = side > 0 ? x + edge + 20 : x - edge - 20 - w;
      let top = y - edge - 16 - h / 2;
      for (const t of taken.sort((a, b) => b.top - a.top)) {
        if (left < t.left + t.w + 6 && left + w + 6 > t.left && top < t.top + t.h + 6 && top + h + 6 > t.top) top = t.top - h - 7;
      }
      top = Math.max(4, top);
      // 왼쪽 위 버튼 자리는 비워 둔다
      const right = corner.offsetLeft + corner.offsetWidth + 8;
      if (left < right && top < corner.offsetTop + corner.offsetHeight + 8) left = right;
      taken.push({ left, top, w, h });
      button.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
      const x0 = x + side * edge;
      const y0 = y - edge;
      const dx = (side > 0 ? left : left + w) - x0;
      const dy = top + h / 2 - y0;
      lead.style.width = `${Math.hypot(dx, dy)}px`;
      lead.style.transform = `translate(${x0}px, ${y0}px) rotate(${Math.atan2(dy, dx)}rad)`;
    }
  }

  renderer.setAnimationLoop(() => {
    if (fly) {
      const k = Math.min((performance.now() - fly.began) / VIEW.time, 1);
      const e = 1 - (1 - k) ** 4;
      camera.position.setFromCylindricalCoords(
        THREE.MathUtils.lerp(fly.from.radius, fly.to.radius, e),
        fly.from.theta + fly.turn * e,
        THREE.MathUtils.lerp(fly.from.y, fly.to.y, e),
      );
      controls.target.lerpVectors(fly.t0, fly.target, e);
      setShift(THREE.MathUtils.lerp(fly.s0, fly.s1, e));
      if (k === 1) fly = null;
      dirty = true;
    }
    controls.update();
    if (!dirty) return;
    dirty = false;
    for (const m of marks.values()) m.face.lookAt(camera.position);
    renderer.render(scene, camera);
    placeTags();
  });

  return {
    canvas,
    focus(id) {
      focused = id;
      move(false);
    },
    // levels: 센서 → hot | caution, tags: 이름 → { text, level }
    mark(levels, tags) {
      for (const [id, m] of marks) {
        const level = levels.get(id);
        m.hot.visible = level === 'hot';
        m.caution.visible = level === 'caution';
        m.dot.material.color.set(c[level] ?? c.idle);
        m.dot.scale.setScalar(level ? 1.7 : 1);
      }
      labels = tags;
      dirty = true;
    },
    stop: () => renderer.setAnimationLoop(null),
  };
}
