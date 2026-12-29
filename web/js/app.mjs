// Map drawing, controls and state for the street solar browser page.
// All computation lives in model.mjs; this file only handles the page.

import {
  createNetwork,
  maskForHomes,
  seededShuffle,
  solveVoltages,
  summarizeVoltages,
} from './model.mjs';
import { computeDay, HALF_HOURS_PER_DAY, TRIMMED_THRESHOLD_W } from './day.mjs';

const SVG_NS = 'http://www.w3.org/2000/svg';
const LIMIT = 253;
const DEFAULT_SLIDER = 240.2;
const DEFAULT_BUSBAR = 240.18;
const DEFAULT_ROOF_POWER = 3680;
const DEFAULT_LOAD = 300;
const ZOOM_FACTOR = 2.25;
const BEST_KEY = 'street-solar-limit-best';
const DAY_START_HOUR = 26;
const PLAY_STEP_MS = 250;
const DAY_OVER_THRESHOLD_V = 1e-4;

const els = {
  loadError: document.getElementById('load-error'),
  viewLimit: document.getElementById('view-limit'),
  viewDay: document.getElementById('view-day'),
  dayLoadStatus: document.getElementById('day-load-status'),
  dayLoadError: document.getElementById('day-load-error'),
  dayLoadErrorText: document.getElementById('day-load-error-text'),
  dayRetry: document.getElementById('day-retry'),
  statRoofs: document.getElementById('stat-roofs'),
  statHighest: document.getElementById('stat-highest'),
  statOver: document.getElementById('stat-over'),
  phaseA: document.getElementById('phase-a'),
  phaseB: document.getElementById('phase-b'),
  phaseC: document.getElementById('phase-c'),
  gauge: document.getElementById('voltage-gauge'),
  gaugeMarker: document.getElementById('gauge-marker'),
  map: document.getElementById('map'),
  zoomToggle: document.getElementById('zoom-toggle'),
  houseInfo: document.getElementById('house-info'),
  challengeSection: document.getElementById('challenge-section'),
  challengeLine: document.getElementById('challenge-line'),
  bestCount: document.getElementById('best-count'),
  challengeResult: document.getElementById('challenge-result'),
  settingsWarning: document.getElementById('settings-warning'),
  presetWorst: document.getElementById('preset-worst'),
  presetBest: document.getElementById('preset-best'),
  randomJoin: document.getElementById('random-join'),
  stopRandom: document.getElementById('stop-random'),
  undo: document.getElementById('undo'),
  clear: document.getElementById('clear'),
  randomResult: document.getElementById('random-result'),
  whatIfPanel: document.getElementById('what-if-panel'),
  busbar: document.getElementById('busbar'),
  busbarValue: document.getElementById('busbar-value'),
  threePhase: document.getElementById('three-phase'),
  resetWhatIf: document.getElementById('reset-what-if'),
  limitWhy: document.getElementById('limit-why'),
  dayControls: document.getElementById('day-controls'),
  dayRuleButtons: [...document.querySelectorAll('.rule-btn')],
  dayButtons: [...document.querySelectorAll('.day-btn')],
  dayDate: document.getElementById('day-date'),
  dayVoltage: document.getElementById('day-voltage'),
  dayVoltageValue: document.getElementById('day-voltage-value'),
  dayTime: document.getElementById('day-time'),
  dayTimeValue: document.getElementById('day-time-value'),
  dayPlay: document.getElementById('day-play'),
  dayCalcStatus: document.getElementById('day-calc-status'),
  dayResults: document.getElementById('day-results'),
  dayChart: document.getElementById('day-chart'),
  dayChartDesc: document.getElementById('day-chart-desc'),
  dayBars: document.getElementById('day-bars'),
  dayBarsCaption: document.getElementById('day-bars-caption'),
  dayLost: document.getElementById('day-lost'),
  dayWorst: document.getElementById('day-worst'),
  dayTrimLabel: document.getElementById('day-trim-label'),
  dayTrimHours: document.getElementById('day-trim-hours'),
  dayLowest: document.getElementById('day-lowest'),
  dayYearLine: document.getElementById('day-year-line'),
};

const state = {
  view: 'limit',
  desiredView: 'limit',
  street: null,
  network: null,
  homes: [],
  world: { width: 1, height: 1 },
  transformer: { nx: 0, ny: 0 },
  cables: [],
  roofs: new Uint8Array(55),
  // True when the page placed the roofs (preset or random order), so they do not count as the player's.
  assisted: false,
  history: [],
  selected: null,
  bestValid: loadBest(),
  day: {
    data: null,
    loading: false,
    failed: false,
    loadAttempt: 0,
    attempt: 0,
    rule: 'local',
    dayIndex: 0,
    voltage: 245,
    timeIndex: DAY_START_HOUR,
    result: null,
    resultKey: '',
    computeToken: 0,
    cache: new Map(),
    playing: false,
    playTimer: 0,
    reducedMotion: false,
    barOrder: [],
    barsBuilt: false,
    chart: null,
  },
  settings: {
    slider: DEFAULT_SLIDER,
    roofPowerW: DEFAULT_ROOF_POWER,
    loadW: DEFAULT_LOAD,
    threePhase: false,
  },
  voltages: null,
  summary: null,
  zoomed: false,
  map: {
    width: 0,
    height: 0,
    baseScale: 1,
    baseTx: 0,
    baseTy: 0,
    scale: 1,
    tx: 0,
    ty: 0,
    iconScale: 1,
  },
  positions: [],
  transformerScreen: { x: 0, y: 0 },
  elements: { cablesGroup: null, transformerGroup: null, houses: [], trimFills: [], labelsLayer: null },
  animation: null,
  randomRuns: 0,
};

let resizeRaf = 0;
let dragState = null;

function loadBest() {
  try {
    const raw = window.localStorage.getItem(BEST_KEY);
    if (raw === null) return 0;
    const value = Number(raw);
    if (Number.isInteger(value) && value >= 0 && value <= 51) return value;
  } catch (error) {
    // Ignore unavailable or blocked local storage.
  }
  return 0;
}

function saveBest() {
  try {
    window.localStorage.setItem(BEST_KEY, String(state.bestValid));
  } catch (error) {
    // Ignore unavailable or blocked local storage.
  }
}

function formatVoltage(value) {
  if (value >= 252.5 && value <= 253.5) return value.toFixed(2);
  return value.toFixed(1);
}

function formatSigned(value) {
  if (Math.abs(value) < 0.005) return '0.00';
  return `${value > 0 ? '+' : '-'}${Math.abs(value).toFixed(2)}`;
}

function formatInt(value) {
  return String(Math.round(value)).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}

function roofCount() {
  let count = 0;
  for (let i = 0; i < state.roofs.length; i += 1) count += state.roofs[i] ? 1 : 0;
  return count;
}

function busbarVoltage() {
  if (Math.abs(state.settings.slider - DEFAULT_SLIDER) < 1e-9) return DEFAULT_BUSBAR;
  return state.settings.slider;
}

function isDefaultSettings() {
  return (
    Math.abs(state.settings.slider - DEFAULT_SLIDER) < 1e-9 &&
    state.settings.roofPowerW === DEFAULT_ROOF_POWER &&
    state.settings.loadW === DEFAULT_LOAD &&
    !state.settings.threePhase
  );
}

function currentOptions() {
  return {
    busbarVoltage: busbarVoltage(),
    roofPower: state.settings.roofPowerW,
    load: state.settings.loadW,
    threePhase: state.settings.threePhase,
  };
}

function pushHistory() {
  state.history.push({ roofs: Uint8Array.from(state.roofs), assisted: state.assisted });
  if (state.history.length > 200) state.history.shift();
}

function clearRandomResult() {
  els.randomResult.textContent = '';
}

function updateButtons() {
  const animating = state.animation !== null;
  els.undo.disabled = state.history.length === 0;
  els.clear.disabled = animating || roofCount() === 0;
  els.presetWorst.disabled = animating;
  els.presetBest.disabled = animating;
  els.randomJoin.disabled = animating;
  els.stopRandom.hidden = !animating;
}

function normalizeGeometry() {
  const points = [];
  for (const polyline of state.street.cables) {
    for (const point of polyline) points.push(point);
  }
  for (const home of state.street.homes) points.push([home.x, home.y]);
  points.push(state.street.transformer);

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const [x, y] of points) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  state.homes = [...state.street.homes]
    .sort((a, b) => a.number - b.number)
    .map((home) => ({
      ...home,
      nx: home.x - minX,
      ny: home.y - minY,
    }));
  state.cables = state.street.cables.map((polyline) =>
    polyline.map(([x, y]) => [x - minX, y - minY]),
  );
  const [tx, ty] = state.street.transformer;
  state.transformer = { nx: tx - minX, ny: ty - minY };
  state.world = {
    width: Math.max(1, maxX - minX),
    height: Math.max(1, maxY - minY),
  };
}

function buildMapDOM() {
  els.map.textContent = '';
  const cablesGroup = document.createElementNS(SVG_NS, 'g');
  cablesGroup.setAttribute('class', 'cables-layer');
  const path = document.createElementNS(SVG_NS, 'path');
  path.setAttribute('class', 'cables');
  const segments = [];
  for (const polyline of state.cables) {
    if (!polyline.length) continue;
    let piece = `M${polyline[0][0].toFixed(3)} ${polyline[0][1].toFixed(3)}`;
    for (let i = 1; i < polyline.length; i += 1) {
      piece += `L${polyline[i][0].toFixed(3)} ${polyline[i][1].toFixed(3)}`;
    }
    segments.push(piece);
  }
  path.setAttribute('d', segments.join(' '));
  cablesGroup.appendChild(path);
  els.map.appendChild(cablesGroup);

  const transformerGroup = document.createElementNS(SVG_NS, 'g');
  transformerGroup.setAttribute('class', 'transformer-group');
  transformerGroup.setAttribute('aria-hidden', 'true');
  const title = document.createElementNS(SVG_NS, 'title');
  title.textContent = 'Transformer at the busbar';
  transformerGroup.appendChild(title);
  const icon = document.createElementNS(SVG_NS, 'rect');
  icon.setAttribute('class', 'transformer-icon');
  icon.setAttribute('x', '-7');
  icon.setAttribute('y', '-6');
  icon.setAttribute('width', '14');
  icon.setAttribute('height', '12');
  icon.setAttribute('rx', '2');
  transformerGroup.appendChild(icon);
  const letter = document.createElementNS(SVG_NS, 'text');
  letter.setAttribute('class', 'transformer-letter');
  letter.setAttribute('x', '0');
  letter.setAttribute('y', '3.6');
  letter.setAttribute('text-anchor', 'middle');
  letter.textContent = 'T';
  transformerGroup.appendChild(letter);
  els.map.appendChild(transformerGroup);

  const housesLayer = document.createElementNS(SVG_NS, 'g');
  housesLayer.setAttribute('class', 'houses-layer');
  const houses = [];
  const trimFills = [];
  state.homes.forEach((home, index) => {
    const group = document.createElementNS(SVG_NS, 'g');
    group.setAttribute('class', `house phase-${home.phase.toLowerCase()}`);
    group.setAttribute('tabindex', '0');
    group.setAttribute('role', 'button');
    group.setAttribute('aria-pressed', 'false');
    group.innerHTML =
      '<circle class="selected-ring" r="13"></circle>' +
      '<circle class="over-ring" r="12"></circle>' +
      '<polygon class="house-shape" points="0,-11 8,-5 8,7 -8,7 -8,-5"></polygon>' +
      '<g class="panel-symbol">' +
      '<rect x="-4" y="-8" width="8" height="4.5" rx="0.8"></rect>' +
      '<path d="M-1.3 -8v4.5 M1.3 -8v4.5 M-4 -5.75h8"></path>' +
      '</g>' +
      `<text class="phase-letter" x="0" y="3.6" text-anchor="middle">${home.phase}</text>` +
      '<g class="warning-badge">' +
      '<circle cx="10" cy="-10" r="6"></circle>' +
      '<text x="10" y="-6.4" text-anchor="middle">!</text>' +
      '</g>' +
      '<g class="trim-indicator" aria-hidden="true">' +
      '<text class="trim-arrow" x="-12" y="-5" text-anchor="middle">↓</text>' +
      '<rect class="trim-level-track" x="9.5" y="-3" width="4.5" height="10" rx="1"></rect>' +
      '<rect class="trim-level-fill" x="10" y="7" width="3.5" height="0" rx="0.6"></rect>' +
      '</g>' +
      '<circle class="focus-ring" r="14"></circle>';
    group.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ' || event.key === 'Spacebar') {
        event.preventDefault();
        toggleHouse(index);
      }
    });
    housesLayer.appendChild(group);
    houses.push(group);
    trimFills.push(group.querySelector('.trim-level-fill'));
  });
  els.map.appendChild(housesLayer);

  const labelsLayer = document.createElementNS(SVG_NS, 'g');
  labelsLayer.setAttribute('class', 'labels-layer');
  labelsLayer.setAttribute('aria-hidden', 'true');
  els.map.appendChild(labelsLayer);

  state.elements = { cablesGroup, transformerGroup, houses, trimFills, labelsLayer };
}

function clampView() {
  const map = state.map;
  const world = state.world;
  const margin = 24;
  const contentWidth = map.scale * world.width;
  const contentHeight = map.scale * world.height;
  if (contentWidth <= map.width - 2 * margin) {
    map.tx = (map.width - contentWidth) / 2;
  } else {
    map.tx = Math.min(margin, Math.max(map.width - margin - contentWidth, map.tx));
  }
  if (contentHeight <= map.height - 2 * margin) {
    map.ty = (map.height + contentHeight) / 2;
  } else {
    map.ty = Math.min(
      margin + contentHeight,
      Math.max(map.height - margin, map.ty),
    );
  }
}

function relaxPositions(basePositions, minSeparation, maxShift) {
  const width = state.map.width;
  const height = state.map.height;
  const positions = basePositions.map((point) => ({ x: point.x, y: point.y }));
  const base = basePositions;
  for (let iteration = 0; iteration < 16; iteration += 1) {
    let moved = false;
    for (let i = 0; i < positions.length; i += 1) {
      for (let j = i + 1; j < positions.length; j += 1) {
        let dx = positions[j].x - positions[i].x;
        let dy = positions[j].y - positions[i].y;
        let distance = Math.hypot(dx, dy);
        if (distance >= minSeparation - 0.01) continue;
        if (distance < 1e-4) {
          const angle = (((i * 7 + j * 13) % 360) * Math.PI) / 180;
          dx = Math.cos(angle);
          dy = Math.sin(angle);
          distance = 1;
        }
        const push = (minSeparation - distance) * 0.5;
        const ux = dx / distance;
        const uy = dy / distance;
        positions[i].x -= ux * push;
        positions[i].y -= uy * push;
        positions[j].x += ux * push;
        positions[j].y += uy * push;
        moved = true;
      }
    }
    for (let i = 0; i < positions.length; i += 1) {
      const dx = positions[i].x - base[i].x;
      const dy = positions[i].y - base[i].y;
      const shift = Math.hypot(dx, dy);
      if (shift > maxShift) {
        positions[i].x = base[i].x + (dx * maxShift) / shift;
        positions[i].y = base[i].y + (dy * maxShift) / shift;
      }
      positions[i].x = Math.min(width - 4, Math.max(4, positions[i].x));
      positions[i].y = Math.min(height - 4, Math.max(4, positions[i].y));
    }
    if (!moved) break;
  }
  return positions;
}

function rectsOverlap(a, b, margin = 2) {
  return (
    a.x < b.x + b.w + margin &&
    a.x + a.w + margin > b.x &&
    a.y < b.y + b.h + margin &&
    a.y + a.h + margin > b.y
  );
}

function labelTextWidth(text) {
  return Math.ceil(text.length * 6.3) + 12;
}

function placeLabel(item, obstacles, placed, anchor) {
  const map = state.map;
  const width = Math.min(map.width - 6, labelTextWidth(item.text));
  const height = 18;
  const radii = [12, 18, 26, 36, 48, 62, 78, 96, 116, 140];
  const angles = [
    0,
    -0.5,
    0.5,
    Math.PI,
    Math.PI - 0.5,
    Math.PI + 0.5,
    -Math.PI / 2,
    Math.PI / 2,
    -Math.PI / 4,
    Math.PI / 4,
    (-3 * Math.PI) / 4,
    (3 * Math.PI) / 4,
  ];
  const clamp = (rect) => {
    const x = Math.min(map.width - width - 3, Math.max(3, rect.x));
    const y = Math.min(map.height - height - 3, Math.max(3, rect.y));
    return { x, y, w: width, h: height };
  };
  const isFree = (rect, checkLabels = true) => {
    for (const obstacle of obstacles) {
      if (rectsOverlap(rect, obstacle, 2)) return false;
    }
    if (checkLabels) {
      for (const other of placed) {
        if (rectsOverlap(rect, other, 2)) return false;
      }
    }
    return true;
  };

  for (const radius of radii) {
    for (const angle of angles) {
      const cx = anchor.x + Math.cos(angle) * radius;
      const cy = anchor.y + Math.sin(angle) * radius;
      const rect = clamp({ x: cx - width / 2, y: cy - height / 2, w: width, h: height });
      if (isFree(rect)) return rect;
    }
  }

  let best = null;
  let bestDistance = Infinity;
  for (let y = 3; y <= map.height - height - 3; y += 8) {
    for (let x = 3; x <= map.width - width - 3; x += 8) {
      const rect = { x, y, w: width, h: height };
      if (!isFree(rect)) continue;
      const distance = (x + width / 2 - anchor.x) ** 2 + (y + height / 2 - anchor.y) ** 2;
      if (distance < bestDistance) {
        bestDistance = distance;
        best = rect;
      }
    }
  }
  if (best) return best;
  for (let y = 3; y <= map.height - height - 3; y += 8) {
    for (let x = 3; x <= map.width - width - 3; x += 8) {
      const rect = { x, y, w: width, h: height };
      if (isFree(rect, false)) return rect;
    }
  }
  return clamp({ x: anchor.x - width / 2, y: anchor.y - height / 2, w: width, h: height });
}

function renderLabels() {
  const layer = state.elements.labelsLayer;
  if (!layer || !state.map.width || !state.positions.length) return;
  layer.textContent = '';
  const iconScale = state.map.iconScale;
  const obstacles = [];
  for (const point of state.positions) {
    const half = 13 * iconScale;
    obstacles.push({ x: point.x - half, y: point.y - half, w: 2 * half, h: 2 * half });
  }
  obstacles.push({
    x: state.transformerScreen.x - 9 * iconScale,
    y: state.transformerScreen.y - 9 * iconScale,
    w: 18 * iconScale,
    h: 18 * iconScale,
  });

  const items = [
    { kind: 'transformer', text: 'Transformer', classes: 'label-transformer' },
  ];
  if (state.summary) {
    const highest = state.summary.highestIndex;
    const over = new Set(state.summary.overLimit);
    if (over.has(highest)) {
      items.push({
        kind: 'home',
        index: highest,
        text: `Highest ${formatVoltage(state.voltages[highest])} V`,
        classes: 'label-over label-highest',
      });
    } else {
      items.push({
        kind: 'home',
        index: highest,
        text: `Highest ${formatVoltage(state.voltages[highest])} V`,
        classes: 'label-highest',
      });
    }
    if (state.view !== 'day') {
      for (const index of state.summary.overLimit) {
        if (index === highest) continue;
        items.push({
          kind: 'home',
          index,
          text: `${formatVoltage(state.voltages[index])} V`,
          classes: 'label-over',
        });
      }
    }
  }

  const placed = [];
  for (const item of items) {
    const anchor =
      item.kind === 'transformer'
        ? state.transformerScreen
        : state.positions[item.index];
    const rect = placeLabel(item, obstacles, placed, anchor);
    placed.push(rect);
    const cx = rect.x + rect.w / 2;
    const cy = rect.y + rect.h / 2;
    const dx = cx - anchor.x;
    const dy = cy - anchor.y;
    const distance = Math.hypot(dx, dy);
    const startRadius = (item.kind === 'transformer' ? 9 : 12) * iconScale;
    if (distance > startRadius + 4) {
      const line = document.createElementNS(SVG_NS, 'line');
      line.setAttribute('class', 'label-leader');
      line.setAttribute('x1', (anchor.x + (dx / distance) * startRadius).toFixed(2));
      line.setAttribute('y1', (anchor.y + (dy / distance) * startRadius).toFixed(2));
      line.setAttribute('x2', cx.toFixed(2));
      line.setAttribute('y2', cy.toFixed(2));
      layer.appendChild(line);
    }
    const group = document.createElementNS(SVG_NS, 'g');
    group.setAttribute('class', `map-label ${item.classes}`);
    group.setAttribute('transform', `translate(${rect.x.toFixed(2)} ${rect.y.toFixed(2)})`);
    const background = document.createElementNS(SVG_NS, 'rect');
    background.setAttribute('class', 'label-bg');
    background.setAttribute('width', String(rect.w));
    background.setAttribute('height', String(rect.h));
    background.setAttribute('rx', '3');
    group.appendChild(background);
    const text = document.createElementNS(SVG_NS, 'text');
    text.setAttribute('class', 'label-text');
    text.setAttribute('x', '5');
    text.setAttribute('y', '12.8');
    text.textContent = item.text;
    group.appendChild(text);
    layer.appendChild(group);
  }
}

function applyView() {
  if (!state.world || !state.elements.cablesGroup) return;
  const map = state.map;
  state.elements.cablesGroup.setAttribute(
    'transform',
    `translate(${map.tx.toFixed(3)} ${map.ty.toFixed(3)}) scale(${map.scale.toFixed(6)} ${(-map.scale).toFixed(6)})`,
  );
  const basePositions = state.homes.map((home) => ({
    x: map.tx + map.scale * home.nx,
    y: map.ty - map.scale * home.ny,
  }));
  const minSeparation = 15 * map.iconScale;
  state.positions = relaxPositions(basePositions, minSeparation, 13);
  state.transformerScreen = {
    x: map.tx + map.scale * state.transformer.nx,
    y: map.ty - map.scale * state.transformer.ny,
  };
  state.elements.houses.forEach((group, index) => {
    const point = state.positions[index];
    group.setAttribute(
      'transform',
      `translate(${point.x.toFixed(2)} ${point.y.toFixed(2)}) scale(${map.iconScale.toFixed(3)})`,
    );
  });
  state.elements.transformerGroup.setAttribute(
    'transform',
    `translate(${state.transformerScreen.x.toFixed(2)} ${state.transformerScreen.y.toFixed(2)}) scale(${map.iconScale.toFixed(3)})`,
  );
  renderLabels();
}

function layoutMap() {
  if (!state.street) return;
  const rect = els.map.getBoundingClientRect();
  const width = Math.max(240, Math.round(rect.width || 360));
  const height = Math.max(220, Math.round(rect.height || 340));
  const map = state.map;
  map.width = width;
  map.height = height;
  els.map.setAttribute('viewBox', `0 0 ${width} ${height}`);
  const pad = width < 560 ? 20 : 28;
  const world = state.world;
  const baseScale = Math.min(
    (width - 2 * pad) / world.width,
    (height - 2 * pad) / world.height,
  );
  map.baseScale = Math.max(0.001, baseScale);
  map.baseTx = (width - map.baseScale * world.width) / 2;
  map.baseTy = (height + map.baseScale * world.height) / 2;
  map.iconScale = Math.max(0.78, Math.min(1, width / 760));
  if (state.zoomed) {
    map.scale = map.baseScale * ZOOM_FACTOR;
    map.tx = width / 2 - (map.scale * world.width) / 2;
    map.ty = height / 2 + (map.scale * world.height) / 2;
    clampView();
  } else {
    map.scale = map.baseScale;
    map.tx = map.baseTx;
    map.ty = map.baseTy;
  }
  applyView();
  if (state.view === 'day' && state.day.result) {
    renderDayChart(state.day.result);
  }
}

function setZoom(zoomed) {
  state.zoomed = zoomed;
  els.zoomToggle.textContent = zoomed ? 'Whole street' : 'Zoom in';
  els.zoomToggle.setAttribute(
    'aria-label',
    zoomed ? 'Show the whole street' : 'Zoom in on the street',
  );
  els.map.classList.toggle('zoomed', zoomed);
  if (!zoomed) {
    const map = state.map;
    map.scale = map.baseScale;
    map.tx = map.baseTx;
    map.ty = map.baseTy;
    applyView();
  } else {
    const map = state.map;
    map.scale = map.baseScale * ZOOM_FACTOR;
    map.tx = map.width / 2 - (map.scale * state.world.width) / 2;
    map.ty = map.height / 2 + (map.scale * state.world.height) / 2;
    clampView();
    applyView();
  }
}

function updateStats() {
  if (!state.summary) return;
  const summary = state.summary;
  const isDay = state.view === 'day';
  const phaseCounts = { A: 0, B: 0, C: 0 };
  if (isDay) {
    for (let i = 0; i < state.homes.length; i += 1) {
      phaseCounts[state.homes[i].phase] += 1;
    }
  } else {
    for (let i = 0; i < state.roofs.length; i += 1) {
      if (state.roofs[i]) phaseCounts[state.homes[i].phase] += 1;
    }
  }
  els.statRoofs.textContent = String(isDay ? state.homes.length : roofCount());
  els.statHighest.textContent = formatVoltage(summary.maxVoltage);
  els.statHighest.classList.toggle('over', summary.overLimit.length > 0);
  els.statOver.textContent = String(summary.overLimit.length);
  els.phaseA.textContent = String(phaseCounts.A);
  els.phaseB.textContent = String(phaseCounts.B);
  els.phaseC.textContent = String(phaseCounts.C);

  const percent = Math.min(
    100,
    Math.max(0, ((summary.maxVoltage - 230) / (258 - 230)) * 100),
  );
  els.gaugeMarker.style.left = `${percent.toFixed(2)}%`;
  const over = summary.maxVoltage > LIMIT + 1e-9;
  els.gaugeMarker.classList.toggle('over', over);
  els.gauge.setAttribute('aria-valuenow', summary.maxVoltage.toFixed(2));
  els.gauge.setAttribute(
    'aria-valuetext',
    `${formatVoltage(summary.maxVoltage)} volts${over ? ', over the 253 volt limit' : ''}`,
  );
  if (isDay) {
    let trimmedNow = 0;
    const result = state.day.result;
    if (result) {
      const available = Number(state.day.data.days[state.day.dayIndex].roof_w[state.day.timeIndex]);
      const row = result.power[state.day.timeIndex];
      for (let i = 0; i < row.length; i += 1) {
        if (available - row[i] > TRIMMED_THRESHOLD_W) trimmedNow += 1;
      }
    }
    els.map.setAttribute(
      'aria-label',
      `Street map of 55 houses on phases A, B and C at ${formatTime(state.day.timeIndex)}. ` +
        `All 55 homes have solar roofs, highest voltage ${formatVoltage(summary.maxVoltage)} volts, ` +
        `${summary.overLimit.length} homes over the 253 volt limit, ${trimmedNow} homes trimmed now.`,
    );
  } else {
    els.map.setAttribute(
      'aria-label',
      `Street map of 55 houses on phases A, B and C, with cables and a transformer at the busbar. ` +
        `${roofCount()} roofs installed, highest voltage ${formatVoltage(summary.maxVoltage)} volts, ` +
        `${summary.overLimit.length} homes over the 253 volt limit.`,
    );
  }
}

function updateHouseStates() {
  if (!state.summary) return;
  const houses = state.elements.houses;
  for (let i = 0; i < houses.length; i += 1) {
    const house = state.homes[i];
    const solar = state.roofs[i] === 1;
    const over = state.summary.overLimit.includes(i);
    const selected = state.selected === i;
    const voltage = state.voltages[i];
    const group = houses[i];
    group.classList.toggle('solar', solar);
    group.classList.toggle('over', over);
    group.classList.toggle('selected', selected);
    group.classList.remove('trimmed');
    group.setAttribute('aria-pressed', solar ? 'true' : 'false');
    group.setAttribute(
      'aria-label',
      `House ${house.number}, phase ${house.phase}, ${solar ? 'solar roof' : 'no solar'}, ` +
        `${formatVoltage(voltage)} volts${over ? ', over the 253 volt limit' : ''}. ` +
        `Press Enter or Space to ${solar ? 'remove' : 'add'} solar.`,
    );
  }
}

function updateHouseInfo() {
  if (state.selected === null || !state.summary) {
    els.houseInfo.textContent = 'Tap a house to see its details.';
    return;
  }
  if (state.view === 'day') {
    const result = state.day.result;
    if (!result) {
      els.houseInfo.textContent = 'Tap a house to see its details.';
      return;
    }
    const index = state.selected;
    const hour = state.day.timeIndex;
    const house = state.homes[index];
    const available = Number(state.day.data.days[state.day.dayIndex].roof_w[hour]);
    const power = result.power[hour][index];
    const voltage = result.voltages[hour][index];
    const share = available > 0 ? Math.max(0, Math.min(1, power / available)) : 1;
    const trimmed = available - power > TRIMMED_THRESHOLD_W;
    els.houseInfo.textContent =
      `House ${house.number}, phase ${house.phase} at ${formatTime(hour)}: ` +
      `${formatVoltage(voltage)} V, ${Math.round(share * 100)} % of its solar power` +
      `${trimmed ? ' (trimmed)' : ''}.`;
    return;
  }
  const index = state.selected;
  const house = state.homes[index];
  const solar = state.roofs[index] === 1;
  const alternative = Uint8Array.from(state.roofs);
  alternative[index] = solar ? 0 : 1;
  const alternativeVoltages = solveVoltages(state.network, alternative, currentOptions());
  const alternativeSummary = summarizeVoltages(alternativeVoltages, LIMIT);
  const change = alternativeSummary.maxVoltage - state.summary.maxVoltage;
  const action = solar ? 'Removing' : 'Adding';
  els.houseInfo.textContent =
    `House ${house.number}, phase ${house.phase}: ${formatVoltage(state.voltages[index])} V. ` +
    `${action} its roof would change the street's highest voltage by ${formatSigned(change)} V.`;
}

function updateChallenge() {
  const count = roofCount();
  const over = state.summary.overLimit.length;
  const valid = over === 0;
  const defaults = isDefaultSettings();
  if (defaults && valid && !state.assisted && count > state.bestValid) {
    state.bestValid = count;
    saveBest();
  }
  els.bestCount.textContent = `Your own best: ${state.bestValid}. Only streets you build from empty count.`;
  els.settingsWarning.hidden = defaults;
  const facts = state.street.facts;
  if (defaults && valid && count === facts.maximum_roofs) {
    els.challengeResult.textContent =
      `${state.assisted ? 'This is' : 'You found'} one of the ${formatInt(facts.fitting_51)} choices ` +
      `that work, out of ${formatInt(facts.choices_51)}.` +
      (state.assisted ? ' Press Clear and find one yourself.' : '');
  } else if (!defaults) {
    els.challengeResult.textContent =
      'Custom settings are in use; this street is not counted toward the challenge.';
  } else if (!valid) {
    els.challengeResult.textContent = `${over} ${over === 1 ? 'home is' : 'homes are'} over 253 V.`;
  } else if (count === 0) {
    els.challengeResult.textContent = 'No roofs yet; every home is within the limit.';
  } else {
    els.challengeResult.textContent =
      `${count} ${count === 1 ? 'roof' : 'roofs'} installed; every home is at or below 253 V.`;
  }
}

function recalc() {
  if (!state.network) return;
  const voltages = solveVoltages(state.network, state.roofs, currentOptions());
  const summary = summarizeVoltages(voltages, LIMIT);
  state.voltages = voltages;
  state.summary = summary;
  updateStats();
  updateHouseStates();
  renderLabels();
  updateChallenge();
  updateHouseInfo();
  updateButtons();
}

function stopAnimation(mode) {
  if (!state.animation) return false;
  window.clearTimeout(state.animation.timer);
  state.animation = null;
  els.stopRandom.hidden = true;
  if (mode === 'stopped') {
    els.randomResult.textContent = `Stopped at ${roofCount()} roofs.`;
  }
  updateButtons();
  return true;
}

function toggleHouse(index) {
  if (state.view === 'day') {
    state.selected = state.selected === index ? null : index;
    if (state.day.result) renderDayTime();
    updateHouseInfo();
    return;
  }
  stopAnimation(null);
  pushHistory();
  state.roofs[index] = state.roofs[index] ? 0 : 1;
  if (roofCount() === 0) state.assisted = false;
  state.selected = index;
  clearRandomResult();
  recalc();
}

function applyPreset(key) {
  stopAnimation(null);
  const preset = state.street.presets[key];
  if (!preset) return;
  pushHistory();
  state.roofs = maskForHomes(preset.homes, state.homes.length);
  state.assisted = true;
  clearRandomResult();
  recalc();
}

function clearRoofs() {
  stopAnimation(null);
  if (roofCount() === 0) return;
  pushHistory();
  state.roofs = new Uint8Array(state.homes.length);
  state.assisted = false;
  state.selected = null;
  clearRandomResult();
  recalc();
}

function handleUndo() {
  stopAnimation(null);
  if (state.history.length === 0) return;
  const previous = state.history.pop();
  state.roofs = previous.roofs;
  state.assisted = previous.assisted;
  clearRandomResult();
  recalc();
}

function showRandomResult(result) {
  let text;
  if (result.violated) {
    text =
      `First violation at roof ${result.roofCount} (house ${result.homeNumber}): ` +
      `${formatVoltage(result.maxV)} V. ${result.roofCount - 1} roofs fit before it.`;
    if (isDefaultSettings()) {
      const adoption = state.street.facts.random_adoption;
      text +=
        ` Typical: ${Math.round(adoption.p50)}, usually between ` +
        `${Math.round(adoption.p5)} and ${Math.round(adoption.p95)}.`;
    }
  } else {
    text = `All ${state.homes.length} roofs fit with these settings.`;
  }
  els.randomResult.textContent = text;
}

function advanceToViolation(order) {
  const mask = new Uint8Array(state.homes.length);
  for (let index = 0; index < order.length; index += 1) {
    const homeNumber = order[index];
    mask[homeNumber - 1] = 1;
    const voltages = solveVoltages(state.network, mask, currentOptions());
    const summary = summarizeVoltages(voltages, LIMIT);
    if (summary.overLimit.length > 0 || index === order.length - 1) {
      return {
        mask,
        roofCount: index + 1,
        homeNumber,
        maxV: summary.maxVoltage,
        violated: summary.overLimit.length > 0,
      };
    }
  }
  return { mask, roofCount: order.length, homeNumber: order[order.length - 1], maxV: 0, violated: false };
}

function startRandom() {
  stopAnimation(null);
  const reduced =
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  pushHistory();
  state.selected = null;
  state.roofs = new Uint8Array(state.homes.length);
  state.assisted = true;
  clearRandomResult();
  const run = state.randomRuns;
  state.randomRuns += 1;
  const order = seededShuffle(55 + run, state.homes.length);
  if (reduced) {
    const result = advanceToViolation(order);
    state.roofs = result.mask;
    recalc();
    showRandomResult(result);
    return;
  }
  recalc();
  const animation = { order, index: 0, timer: 0 };
  state.animation = animation;
  updateButtons();
  const step = () => {
    if (state.animation !== animation) return;
    const homeNumber = order[animation.index];
    animation.index += 1;
    state.roofs[homeNumber - 1] = 1;
    recalc();
    const summary = state.summary;
    if (summary.overLimit.length > 0 || animation.index >= order.length) {
      state.animation = null;
      els.stopRandom.hidden = true;
      updateButtons();
      showRandomResult({
        mask: Uint8Array.from(state.roofs),
        roofCount: animation.index,
        homeNumber,
        maxV: summary.maxVoltage,
        violated: summary.overLimit.length > 0,
      });
      return;
    }
    animation.timer = window.setTimeout(step, 165);
  };
  animation.timer = window.setTimeout(step, 165);
}

function handleTap(clientX, clientY) {
  if (!state.positions.length) return;
  const rect = els.map.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const x = clientX - rect.left;
  const y = clientY - rect.top;
  let nearest = -1;
  let bestDistance = Infinity;
  for (let i = 0; i < state.positions.length; i += 1) {
    const dx = state.positions[i].x - x;
    const dy = state.positions[i].y - y;
    const distance = dx * dx + dy * dy;
    if (distance < bestDistance) {
      bestDistance = distance;
      nearest = i;
    }
  }
  if (nearest >= 0 && bestDistance <= 42 * 42) {
    toggleHouse(nearest);
  }
}

function bindMapPointer() {
  els.map.addEventListener('pointerdown', (event) => {
    if (event.pointerType === 'mouse' && event.button !== 0) return;
    dragState = {
      id: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      lastX: event.clientX,
      lastY: event.clientY,
      moved: false,
      panning: state.zoomed,
    };
    if (state.zoomed) {
      if (typeof els.map.setPointerCapture === 'function') {
        els.map.setPointerCapture(event.pointerId);
      }
      els.map.classList.add('dragging');
      event.preventDefault();
    }
  });
  els.map.addEventListener('pointermove', (event) => {
    if (!dragState || event.pointerId !== dragState.id) return;
    const dx = event.clientX - dragState.lastX;
    const dy = event.clientY - dragState.lastY;
    dragState.lastX = event.clientX;
    dragState.lastY = event.clientY;
    const total = Math.hypot(
      event.clientX - dragState.startX,
      event.clientY - dragState.startY,
    );
    if (total > 5) dragState.moved = true;
    if (state.zoomed && dragState.panning) {
      state.map.tx += dx;
      state.map.ty += dy;
      clampView();
      applyView();
      event.preventDefault();
    }
  });
  const finish = (event, canceled) => {
    if (!dragState || event.pointerId !== dragState.id) return;
    const wasMoved = dragState.moved;
    dragState = null;
    els.map.classList.remove('dragging');
    if (typeof els.map.releasePointerCapture === 'function') {
      try {
        els.map.releasePointerCapture(event.pointerId);
      } catch (error) {
        // The pointer may already have been released.
      }
    }
    if (!canceled && !wasMoved) handleTap(event.clientX, event.clientY);
  };
  els.map.addEventListener('pointerup', (event) => finish(event, false));
  els.map.addEventListener('pointercancel', (event) => finish(event, true));
}

function updateSettingsDisplay() {
  els.busbar.value = String(state.settings.slider);
  els.busbarValue.textContent = `${state.settings.slider.toFixed(1)} V`;
  els.threePhase.checked = state.settings.threePhase;
  for (const input of document.querySelectorAll('input[name="roof-power"]')) {
    input.checked = Number(input.value) === state.settings.roofPowerW;
  }
  for (const input of document.querySelectorAll('input[name="day-load"]')) {
    input.checked = Number(input.value) === state.settings.loadW;
  }
}

function resetSettings() {
  state.settings.slider = DEFAULT_SLIDER;
  state.settings.roofPowerW = DEFAULT_ROOF_POWER;
  state.settings.loadW = DEFAULT_LOAD;
  state.settings.threePhase = false;
  updateSettingsDisplay();
}

function bindControls() {
  els.zoomToggle.addEventListener('click', () => setZoom(!state.zoomed));
  els.presetWorst.addEventListener('click', () => applyPreset('worst_seven'));
  els.presetBest.addEventListener('click', () => applyPreset('best_51'));
  els.randomJoin.addEventListener('click', startRandom);
  els.stopRandom.addEventListener('click', () => stopAnimation('stopped'));
  els.undo.addEventListener('click', handleUndo);
  els.clear.addEventListener('click', clearRoofs);

  els.busbar.addEventListener('input', () => {
    stopAnimation(null);
    state.settings.slider = Number(els.busbar.value);
    els.busbarValue.textContent = `${state.settings.slider.toFixed(1)} V`;
    clearRandomResult();
    recalc();
  });
  els.threePhase.addEventListener('change', () => {
    stopAnimation(null);
    state.settings.threePhase = els.threePhase.checked;
    clearRandomResult();
    recalc();
  });
  for (const input of document.querySelectorAll('input[name="roof-power"]')) {
    input.addEventListener('change', () => {
      if (!input.checked) return;
      stopAnimation(null);
      state.settings.roofPowerW = Number(input.value);
      clearRandomResult();
      recalc();
    });
  }
  for (const input of document.querySelectorAll('input[name="day-load"]')) {
    input.addEventListener('change', () => {
      if (!input.checked) return;
      stopAnimation(null);
      state.settings.loadW = Number(input.value);
      clearRandomResult();
      recalc();
    });
  }
  els.resetWhatIf.addEventListener('click', () => {
    stopAnimation(null);
    resetSettings();
    clearRandomResult();
    recalc();
  });

  window.addEventListener('resize', () => {
    cancelAnimationFrame(resizeRaf);
    resizeRaf = requestAnimationFrame(() => {
      const rect = els.map.getBoundingClientRect();
      if (
        Math.round(rect.width) === state.map.width &&
        Math.round(rect.height) === state.map.height
      ) {
        return;
      }
      layoutMap();
    });
  });
  if (typeof ResizeObserver === 'function') {
    const observer = new ResizeObserver(() => {
      cancelAnimationFrame(resizeRaf);
      resizeRaf = requestAnimationFrame(() => {
        const rect = els.map.getBoundingClientRect();
        if (!Math.round(rect.width) || !Math.round(rect.height)) return;
        if (
          Math.round(rect.width) === state.map.width &&
          Math.round(rect.height) === state.map.height
        ) {
          return;
        }
        layoutMap();
      });
    });
    observer.observe(els.map);
  }
  bindMapPointer();
}

function formatTime(index) {
  const totalMinutes = index * 30;
  const hours = Math.floor(totalMinutes / 60);
  const minutes = totalMinutes % 60;
  return `${String(hours).padStart(2, '0')}:${minutes === 0 ? '00' : '30'}`;
}

function formatYearVoltage(value) {
  if (Math.abs(value - Math.round(value)) < 1e-9) return String(Math.round(value));
  return String(value);
}

function formatYearLoss(value) {
  return value.toFixed(1);
}

function dayCurrentDay() {
  if (!state.day.data || !state.day.data.days) return null;
  return state.day.data.days[state.day.dayIndex] || null;
}

function dayResultKey() {
  return `${state.day.dayIndex}|${state.day.rule}|${state.day.voltage}`;
}

function formatDate(iso) {
  return new Date(`${iso}T12:00:00Z`).toLocaleDateString('en-GB', {
    day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC',
  });
}

function updateDayControlsUI() {
  const day = dayCurrentDay();
  const dayId = day ? day.id : ['sunniest', 'ordinary', 'hardest', 'dark'][state.day.dayIndex];
  for (const button of els.dayRuleButtons) {
    button.setAttribute('aria-pressed', button.dataset.rule === state.day.rule ? 'true' : 'false');
  }
  for (const button of els.dayButtons) {
    button.setAttribute('aria-pressed', button.dataset.day === dayId ? 'true' : 'false');
  }
  els.dayVoltage.value = String(state.day.voltage);
  els.dayVoltageValue.textContent = `${state.day.voltage.toFixed(1)} V`;
  els.dayTime.value = String(state.day.timeIndex);
  els.dayTimeValue.textContent = formatTime(state.day.timeIndex);
  els.dayDate.textContent = day ? formatDate(day.date) : '';
  els.dayPlay.textContent = state.day.playing ? 'Pause' : 'Play';
  els.dayPlay.setAttribute('aria-pressed', state.day.playing ? 'true' : 'false');
  els.dayPlay.disabled = state.day.reducedMotion;
  els.dayPlay.title = state.day.reducedMotion
    ? 'Animation is off because reduced motion is preferred.'
    : '';
}

function updateViewSelection() {
  const isDay = state.view === 'day';
  document.getElementById('lead').textContent = isDay
    ? 'Follow the voltage in every home through one day of 2013.'
    : 'Tap a house to add solar panels. Keep every home at or below 253 volts.';
  document.body.classList.toggle('view-day', isDay);
  document.body.classList.toggle('view-limit', !isDay);
  els.viewLimit.setAttribute('aria-pressed', isDay ? 'false' : 'true');
  els.viewDay.setAttribute('aria-pressed', isDay ? 'true' : 'false');
  els.dayControls.hidden = !isDay;
  els.dayResults.hidden = !isDay;
  els.challengeSection.hidden = isDay;
  els.whatIfPanel.hidden = isDay;
  els.limitWhy.hidden = isDay;
}

function validateDayData(data) {
  if (!data || typeof data !== 'object') throw new Error('day.json is not an object');
  if (!Array.isArray(data.days) || data.days.length !== 4) {
    throw new Error('day.json must have four days');
  }
  for (const day of data.days) {
    if (
      !day ||
      typeof day.id !== 'string' ||
      typeof day.name !== 'string' ||
      typeof day.date !== 'string'
    ) {
      throw new Error('day.json has an incomplete day entry');
    }
    if (!Array.isArray(day.roof_w) || day.roof_w.length !== HALF_HOURS_PER_DAY) {
      throw new Error('day.json has an invalid roof profile');
    }
    if (!Array.isArray(day.load_10w) || day.load_10w.length !== HALF_HOURS_PER_DAY) {
      throw new Error('day.json has an invalid load profile');
    }
    for (const row of day.load_10w) {
      if (!Array.isArray(row) || row.length !== state.homes.length) {
        throw new Error('day.json has an invalid load row');
      }
    }
  }
  if (!data.year || !data.year.medians || typeof data.year.medians !== 'object') {
    throw new Error('day.json is missing whole-year medians');
  }
  return data;
}

function loadDayData() {
  if (state.day.loading) return;
  const attempt = ++state.day.attempt;
  state.day.loading = true;
  state.day.failed = false;
  els.dayLoadStatus.hidden = false;
  els.dayLoadStatus.textContent = 'Loading the day…';
  els.dayLoadError.hidden = true;
  fetch(new URL('../day.json', import.meta.url), { cache: 'no-store' })
    .then((response) => {
      if (!response.ok) throw new Error(`day.json: HTTP ${response.status}`);
      return response.json();
    })
    .then((data) => {
      if (attempt !== state.day.attempt) return;
      const checked = validateDayData(data);
      state.day.loading = false;
      state.day.data = checked;
      state.day.failed = false;
      state.day.barOrder = [];
      els.dayLoadStatus.hidden = true;
      els.dayLoadError.hidden = true;
      if (state.desiredView === 'day') {
        activateDayView();
      } else {
        updateDayControlsUI();
      }
    })
    .catch(() => {
      if (attempt !== state.day.attempt) return;
      state.day.loading = false;
      state.day.data = null;
      state.day.failed = true;
      els.dayLoadStatus.hidden = true;
      if (state.desiredView === 'day') {
        els.dayLoadErrorText.textContent =
          'Could not load the day data. Check the connection and try again.';
        els.dayLoadError.hidden = false;
        state.desiredView = 'limit';
        updateViewSelection();
      } else {
        els.dayLoadError.hidden = true;
      }
    });
}

function setDesiredView(view) {
  if (view === 'limit') {
    state.desiredView = 'limit';
    state.day.computeToken += 1;
    stopDayPlayback();
    els.dayCalcStatus.textContent = '';
    els.dayLoadStatus.hidden = true;
    els.dayLoadError.hidden = true;
    if (state.view !== 'limit') {
      state.view = 'limit';
      state.selected = null;
      updateViewSelection();
      recalc();
    } else {
      updateViewSelection();
      updateDayControlsUI();
    }
    return;
  }
  const wasDay = state.view === 'day';
  state.desiredView = 'day';
  if (state.day.data) {
    if (wasDay) return;
    activateDayView();
    return;
  }
  els.dayLoadStatus.hidden = false;
  els.dayLoadStatus.textContent = 'Loading the day…';
  els.dayLoadError.hidden = true;
  if (!state.day.loading) loadDayData();
}

function activateDayView() {
  if (!state.day.data) return;
  state.view = 'day';
  state.desiredView = 'day';
  state.selected = null;
  updateViewSelection();
  prepareDayBarOrder();
  updateDayControlsUI();
  const key = dayResultKey();
  if (!state.day.result || state.day.resultKey !== key) {
    requestDayCompute({ resetTime: true });
    return;
  }
  renderDayResult(state.day.result);
  renderDayTime();
}

function prepareDayBarOrder() {
  if (!state.street || state.day.barOrder.length) return;
  const [tx, ty] = state.street.transformer;
  const entries = state.homes.map((home, index) => ({
    index,
    number: home.number,
    distance: Math.hypot(home.x - tx, home.y - ty),
  }));
  entries.sort((a, b) => a.distance - b.distance || a.number - b.number);
  state.day.barOrder = entries.map((entry) => entry.index);
}

function yearLineText(result) {
  const data = state.day.data;
  if (!data || !data.year) return '';
  const medians = data.year.medians;
  let bestValue = null;
  let bestEntry = null;
  let bestDifference = Infinity;
  for (const [key, entry] of Object.entries(medians)) {
    const value = Number(key);
    const difference = Math.abs(value - state.day.voltage);
    if (difference < bestDifference - 1e-12) {
      bestDifference = difference;
      bestValue = value;
      bestEntry = entry;
    }
  }
  if (!bestEntry) return '';
  const prefix = `Over the whole year at ${formatYearVoltage(bestValue)} V: `;
  const streets = data.year.streets;
  const suffix = ` (middle of ${streets} streets).`;
  if (result.rule === 'none') {
    const hours = Math.round(bestEntry.hours);
    return `${prefix}homes would exceed the limit in ${hours} ${hours === 1 ? 'hour' : 'hours'} a year${suffix}`;
  }
  const lost = result.rule === 'equal' ? bestEntry.equal : bestEntry.local;
  const worst =
    result.rule === 'equal' ? formatYearLoss(bestEntry.equal) : String(Math.round(bestEntry.worst));
  return `${prefix}${formatYearLoss(lost)} % lost, worst home ${worst} %${suffix}`;
}

function svgElement(name, attrs = {}, text = null) {
  const element = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs)) {
    element.setAttribute(key, String(value));
  }
  if (text !== null) element.textContent = text;
  return element;
}

function renderDayChart(result) {
  const svg = els.dayChart;
  if (!svg) return;
  const wrap = svg.parentElement;
  const width = Math.max(280, Math.round((wrap && wrap.clientWidth) || 600));
  const height = 240;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  const left = width < 420 ? 46 : 54;
  const right = width < 420 ? 12 : 18;
  const top = 24;
  const bottom = 34;
  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const selected = result.maxVoltage;
  const noTrim = result.noTrimMaxVoltage;
  let lo = LIMIT;
  let hi = LIMIT;
  for (let i = 0; i < HALF_HOURS_PER_DAY; i += 1) {
    lo = Math.min(lo, selected[i], noTrim[i]);
    hi = Math.max(hi, selected[i], noTrim[i]);
  }
  const yMin = Math.floor((lo - 2) / 5) * 5;
  let yMax = Math.ceil((hi + 2) / 5) * 5;
  if (yMax - yMin < 10) yMax = yMin + 10;
  const xFor = (hourIndex) => left + ((hourIndex * 0.5) / 23.5) * plotW;
  const yFor = (value) => top + ((yMax - value) / (yMax - yMin)) * plotH;

  while (svg.firstChild) svg.removeChild(svg.firstChild);
  const title = svgElement('title', { id: 'day-chart-title' }, 'Highest home voltage through the day');
  const desc = svgElement(
    'desc',
    { id: 'day-chart-desc' },
    'Highest home voltage per half hour with the 253 volt limit, the no trimming comparison dashed, and the current time cursor.',
  );
  svg.appendChild(title);
  svg.appendChild(desc);

  const yStart = Math.ceil(yMin / 5) * 5;
  for (let tick = yStart; tick <= yMax; tick += 5) {
    const y = yFor(tick);
    svg.appendChild(
      svgElement('line', { class: 'chart-grid', x1: left, x2: left + plotW, y1: y, y2: y }),
    );
    svg.appendChild(
      svgElement(
        'text',
        { class: 'chart-tick', x: left - 6, y: y + 4, 'text-anchor': 'end' },
        String(tick),
      ),
    );
  }
  svg.appendChild(
    svgElement('line', { class: 'chart-axis', x1: left, x2: left, y1: top, y2: top + plotH }),
  );
  svg.appendChild(
    svgElement(
      'line',
      { class: 'chart-axis', x1: left, x2: left + plotW, y1: top + plotH, y2: top + plotH },
    ),
  );
  svg.appendChild(
    svgElement('text', { class: 'chart-axis-title', x: 6, y: top - 8, 'text-anchor': 'start' }, 'V'),
  );
  for (const hour of [0, 6, 12, 18]) {
    const x = left + (hour / 23.5) * plotW;
    svg.appendChild(
      svgElement(
        'line',
        { class: 'chart-axis', x1: x, x2: x, y1: top + plotH, y2: top + plotH + 4 },
      ),
    );
    svg.appendChild(
      svgElement(
        'text',
        { class: 'chart-tick', x, y: top + plotH + 17, 'text-anchor': 'middle' },
        String(hour),
      ),
    );
  }
  svg.appendChild(
    svgElement(
      'text',
      { class: 'chart-axis-title', x: left + plotW, y: height - 4, 'text-anchor': 'end' },
      'hours',
    ),
  );

  const yLimit = yFor(LIMIT);
  svg.appendChild(
    svgElement(
      'line',
      { class: 'chart-limit', x1: left, x2: left + plotW, y1: yLimit, y2: yLimit },
    ),
  );
  svg.appendChild(
    svgElement(
      'text',
      { class: 'chart-limit-label', x: left + plotW - 2, y: yLimit - 4, 'text-anchor': 'end' },
      '253 V',
    ),
  );

  const pathFor = (values, className) => {
    let d = '';
    for (let i = 0; i < HALF_HOURS_PER_DAY; i += 1) {
      const x = xFor(i).toFixed(2);
      const y = yFor(values[i]).toFixed(2);
      d += `${i === 0 ? 'M' : 'L'}${x} ${y}`;
    }
    svg.appendChild(svgElement('path', { class: className, d }));
  };
  pathFor(noTrim, 'chart-noline');
  pathFor(selected, 'chart-line');
  svg.appendChild(
    svgElement(
      'text',
      { class: 'chart-legend-text', x: left + plotW, y: 14, 'text-anchor': 'end' },
      'Dashed: no trimming',
    ),
  );

  const cursorLine = svgElement('line', {
    class: 'chart-cursor',
    x1: 0,
    x2: 0,
    y1: top,
    y2: top + plotH,
  });
  const cursorDot = svgElement('circle', { class: 'chart-dot', r: 4, cx: 0, cy: 0 });
  svg.appendChild(cursorLine);
  svg.appendChild(cursorDot);
  state.day.chart = { left, top, plotW, plotH, yMin, yMax, xFor, yFor, cursorLine, cursorDot, desc };
  updateDayChartCursor();
}

function updateDayChartCursor() {
  const chart = state.day.chart;
  const result = state.day.result;
  if (!chart || !result) return;
  const hour = state.day.timeIndex;
  const x = chart.xFor(hour);
  const y = chart.yFor(result.maxVoltage[hour]);
  chart.cursorLine.setAttribute('x1', x.toFixed(2));
  chart.cursorLine.setAttribute('x2', x.toFixed(2));
  chart.cursorDot.setAttribute('cx', x.toFixed(2));
  chart.cursorDot.setAttribute('cy', y.toFixed(2));
  chart.desc.textContent =
    `At ${formatTime(hour)} the highest home voltage is ${result.maxVoltage[hour].toFixed(1)} volts; ` +
    `with no trimming it would be ${result.noTrimMaxVoltage[hour].toFixed(1)} volts.`;
}

function renderDayBars(result) {
  prepareDayBarOrder();
  let maxLoss = 0;
  for (let i = 0; i < result.homeLossPct.length; i += 1) {
    if (result.homeLossPct[i] > maxLoss) maxLoss = result.homeLossPct[i];
  }
  els.dayBars.textContent = '';
  for (const index of state.day.barOrder) {
    const home = state.homes[index];
    const pct = result.homeLossPct[index];
    const column = document.createElement('div');
    column.className = 'day-bar-col';
    column.title = `Home ${home.number}, phase ${home.phase}: ${pct.toFixed(2)} %`;
    column.setAttribute('role', 'img');
    column.setAttribute('aria-label', `Home ${home.number}, phase ${home.phase}: ${pct.toFixed(2)} percent lost`);
    const track = document.createElement('div');
    track.className = 'day-bar-track';
    const fill = document.createElement('div');
    fill.className = 'day-bar-fill';
    const share = maxLoss > 0 ? (pct / maxLoss) * 100 : 0;
    fill.style.height = `${Math.max(0, Math.min(100, share)).toFixed(2)}%`;
    track.appendChild(fill);
    column.appendChild(track);
    const phase = document.createElement('span');
    phase.className = 'day-bar-phase';
    phase.textContent = home.phase;
    column.appendChild(phase);
    els.dayBars.appendChild(column);
  }
  if (!state.day.barsScrolled) {
    // On a narrow screen start at the far homes, where the losses are.
    const box = document.getElementById('day-bars-scroll');
    requestAnimationFrame(() => {
      box.scrollLeft = box.scrollWidth;
    });
    state.day.barsScrolled = true;
  }
  els.dayBarsCaption.textContent =
    maxLoss > 0
      ? `Tallest bar: ${maxLoss.toFixed(2)} % of that home's solar energy today.`
      : 'No solar energy was lost today.';
}

function renderDayResult(result) {
  els.dayLost.textContent = result.totalLossPct.toFixed(2);
  const worstHomeText =
    result.rule === 'none' || result.worstHomeLossPct < 0.005
      ? 'None · 0.00 %'
      : `${result.rule === 'equal' ? 'All equal' : `Home ${result.worstHomeIndex + 1}`} · ${result.worstHomeLossPct.toFixed(2)} %`;
  els.dayWorst.textContent = worstHomeText;
  els.dayTrimLabel.textContent =
    result.rule === 'none' ? 'Half hours over 253 V' : 'Half hours with trimming';
  els.dayTrimHours.textContent = String(
    result.rule === 'none' ? result.overLimitHalfHours : result.trimmedHalfHours,
  );
  els.dayLowest.textContent = result.lowestVoltage.toFixed(1);
  els.dayYearLine.textContent = yearLineText(result);
  renderDayChart(result);
  renderDayBars(result);
}

function renderDayTime() {
  const result = state.day.result;
  if (!result || state.view !== 'day') return;
  const hour = state.day.timeIndex;
  const day = dayCurrentDay();
  if (!day) return;
  const voltages = result.voltages[hour];
  const threshold = result.rule === 'none' ? LIMIT + 1e-9 : LIMIT + DAY_OVER_THRESHOLD_V;
  let maxVoltage = -Infinity;
  let highestIndex = 0;
  const overLimit = [];
  for (let i = 0; i < voltages.length; i += 1) {
    if (voltages[i] > maxVoltage) {
      maxVoltage = voltages[i];
      highestIndex = i;
    }
    if (voltages[i] > threshold) overLimit.push(i);
  }
  state.voltages = voltages;
  state.summary = { maxVoltage, highestIndex, overLimit };

  const available = Number(day.roof_w[hour]);
  const houses = state.elements.houses;
  const fills = state.elements.trimFills;
  for (let i = 0; i < houses.length; i += 1) {
    const house = state.homes[i];
    const group = houses[i];
    const voltage = voltages[i];
    const over = voltage > threshold;
    const power = result.power[hour][i];
    const loss = available - power;
    const trimmed = loss > TRIMMED_THRESHOLD_W;
    const share = available > 0 ? Math.max(0, Math.min(1, power / available)) : 1;
    group.classList.toggle('solar', true);
    group.classList.toggle('over', over);
    group.classList.toggle('selected', state.selected === i);
    group.classList.toggle('trimmed', trimmed);
    group.setAttribute('aria-pressed', 'true');
    if (fills[i]) {
      const height = 10 * share;
      fills[i].setAttribute('y', (7 - height).toFixed(2));
      fills[i].setAttribute('height', height.toFixed(2));
    }
    const sharePercent = Math.round(share * 100);
    group.setAttribute(
      'aria-label',
      `House ${house.number}, phase ${house.phase}, solar roof, ${formatVoltage(voltage)} volts` +
        `${over ? ', over the 253 volt limit' : ''}` +
        `${trimmed ? `, trimmed to ${sharePercent} percent of its solar power` : ''}. ` +
        `Press Enter or Space to see its details.`,
    );
  }
  els.dayTime.value = String(hour);
  els.dayTimeValue.textContent = formatTime(hour);
  updateDayControlsUI();
  updateStats();
  renderLabels();
  updateHouseInfo();
  updateDayChartCursor();
}

function requestDayCompute({ resetTime = false } = {}) {
  if (!state.day.data || !state.network) return;
  const token = ++state.day.computeToken;
  const dayIndex = state.day.dayIndex;
  const rule = state.day.rule;
  const voltage = state.day.voltage;
  const key = `${dayIndex}|${rule}|${voltage}`;
  const apply = (result) => {
    if (token !== state.day.computeToken) return;
    state.day.result = result;
    state.day.resultKey = key;
    if (resetTime) state.day.timeIndex = result.mostTrimmingHour;
    state.day.timeIndex = Math.max(
      0,
      Math.min(HALF_HOURS_PER_DAY - 1, state.day.timeIndex),
    );
    els.dayCalcStatus.textContent = '';
    if (state.view === 'day') {
      renderDayResult(result);
      renderDayTime();
    }
  };
  const cached = state.day.cache.get(key);
  if (cached) {
    apply(cached);
    return;
  }
  els.dayCalcStatus.textContent = 'Calculating the day…';
  window.setTimeout(() => {
    if (token !== state.day.computeToken) return;
    const day = state.day.data.days[dayIndex];
    const result = computeDay(state.network, day, rule, {
      busbarVoltage: voltage,
      limit: LIMIT,
    });
    state.day.cache.set(key, result);
    apply(result);
  }, 0);
}

function stopDayPlayback() {
  if (state.day.playTimer) {
    window.clearTimeout(state.day.playTimer);
    state.day.playTimer = 0;
  }
  state.day.playing = false;
}

function startDayPlayback() {
  if (state.day.reducedMotion || !state.day.result) return;
  if (state.day.timeIndex >= HALF_HOURS_PER_DAY - 1) {
    state.day.timeIndex = 0;
    renderDayTime();
  }
  state.day.playing = true;
  updateDayControlsUI();
  const tick = () => {
    if (!state.day.playing) return;
    if (state.day.timeIndex >= HALF_HOURS_PER_DAY - 1) {
      stopDayPlayback();
      updateDayControlsUI();
      return;
    }
    state.day.timeIndex += 1;
    renderDayTime();
    if (state.day.timeIndex >= HALF_HOURS_PER_DAY - 1) {
      stopDayPlayback();
      updateDayControlsUI();
      return;
    }
    state.day.playTimer = window.setTimeout(tick, PLAY_STEP_MS);
  };
  state.day.playTimer = window.setTimeout(tick, PLAY_STEP_MS);
}

function toggleDayPlayback() {
  if (state.day.reducedMotion) return;
  if (state.day.playing) {
    stopDayPlayback();
    updateDayControlsUI();
  } else {
    startDayPlayback();
  }
}

function setupDayMotionPreference() {
  if (typeof window.matchMedia !== 'function') return;
  const query = window.matchMedia('(prefers-reduced-motion: reduce)');
  state.day.reducedMotion = query.matches;
  const apply = () => {
    state.day.reducedMotion = query.matches;
    if (state.day.reducedMotion) stopDayPlayback();
    updateDayControlsUI();
  };
  if (typeof query.addEventListener === 'function') query.addEventListener('change', apply);
  else if (typeof query.addListener === 'function') query.addListener(apply);
  updateDayControlsUI();
}

function bindDayControls() {
  els.viewLimit.addEventListener('click', () => setDesiredView('limit'));
  els.viewDay.addEventListener('click', () => setDesiredView('day'));
  els.dayRetry.addEventListener('click', () => {
    state.desiredView = 'day';
    loadDayData();
  });
  for (const button of els.dayRuleButtons) {
    button.addEventListener('click', () => {
      const rule = button.dataset.rule;
      if (!rule || rule === state.day.rule) return;
      state.day.rule = rule;
      stopDayPlayback();
      updateDayControlsUI();
      requestDayCompute({ resetTime: false });
    });
  }
  for (const button of els.dayButtons) {
    button.addEventListener('click', () => {
      const id = button.dataset.day;
      let nextIndex = ['sunniest', 'ordinary', 'hardest', 'dark'].indexOf(id);
      if (state.day.data) {
        const found = state.day.data.days.findIndex((day) => day.id === id);
        if (found >= 0) nextIndex = found;
      }
      if (nextIndex < 0 || nextIndex === state.day.dayIndex) return;
      state.day.dayIndex = nextIndex;
      stopDayPlayback();
      updateDayControlsUI();
      requestDayCompute({ resetTime: true });
    });
  }
  els.dayVoltage.addEventListener('input', () => {
    state.day.voltage = Number(els.dayVoltage.value);
    stopDayPlayback();
    updateDayControlsUI();
    requestDayCompute({ resetTime: false });
  });
  els.dayTime.addEventListener('input', () => {
    state.day.timeIndex = Number(els.dayTime.value);
    stopDayPlayback();
    renderDayTime();
  });
  els.dayPlay.addEventListener('click', toggleDayPlayback);
  setupDayMotionPreference();
}

async function init() {
  try {
    const response = await fetch(new URL('../street.json', import.meta.url));
    if (!response.ok) throw new Error(`street.json: HTTP ${response.status}`);
    state.street = await response.json();
    state.network = createNetwork(state.street);
    state.bestValid = loadBest();
    normalizeGeometry();
    state.roofs = new Uint8Array(state.homes.length);
    bindControls();
    buildMapDOM();
    bindDayControls();
    updateViewSelection();
    resetSettings();
    els.challengeLine.textContent =
      `Fit as many roofs as you can. The best possible is ${state.street.facts.maximum_roofs}.`;
    layoutMap();
    recalc();
  } catch (error) {
    els.loadError.hidden = false;
    els.loadError.textContent =
      `Could not load the street data (${error.message}). Serve this folder over HTTP ` +
      `so the page can fetch street.json; opening index.html directly from disk usually ` +
      `blocks it.`;
    for (const element of document.querySelectorAll('input, button')) {
      element.disabled = true;
    }
  }
}

init();
