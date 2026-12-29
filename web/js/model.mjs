// Pure model functions for the street solar browser page.
// No DOM access here: every function can be tested in Node.

const SQRT3_OVER_2 = Math.sqrt(3) / 2;
const DEFAULT_BUSBAR_VOLTAGE = 240.18;
const DEFAULT_ROOF_POWER = 3680;
const DEFAULT_LOAD = 300;
const FIXED_POINT_TOLERANCE = 1e-9;
const MAX_ITERATIONS = 200;

const PHASE_INDEX = { A: 0, B: 1, C: 2 };
const PHASE_UNIT_RE = [1, -0.5, -0.5];
const PHASE_UNIT_IM = [0, -SQRT3_OVER_2, SQRT3_OVER_2];

export function phaseIndex(phase) {
  const index = PHASE_INDEX[phase];
  if (index === undefined) throw new Error(`Unknown phase: ${phase}`);
  return index;
}

/** Return a 0/1 roof mask of length `count` from 1-based home numbers. */
export function maskForHomes(homes, count = 55) {
  const mask = new Uint8Array(count);
  for (const home of homes) {
    const index = Number(home) - 1;
    if (!Number.isInteger(index) || index < 0 || index >= count) {
      throw new Error(`Home number out of range: ${home}`);
    }
    mask[index] = 1;
  }
  return mask;
}

function roofsToMask(roofs, count) {
  if (roofs == null) return new Uint8Array(count);
  if (typeof roofs.length === 'number' && roofs.length === count) {
    const mask = new Uint8Array(count);
    for (let i = 0; i < count; i += 1) mask[i] = roofs[i] ? 1 : 0;
    return mask;
  }
  const mask = new Uint8Array(count);
  for (const home of roofs) {
    const index = Number(home) - 1;
    if (!Number.isInteger(index) || index < 0 || index >= count) {
      throw new Error(`Home number out of range: ${home}`);
    }
    mask[index] = 1;
  }
  return mask;
}

/** Unpack the upper-triangle micro-ohm arrays into full ohm matrices. */
function unpackImpedances(street) {
  const impedances = street.impedances || {};
  const count = Number(impedances.n);
  if (!Number.isInteger(count) || count < 1) {
    throw new Error('street.json is missing a valid impedance count');
  }
  const scale = Number(impedances.scale);
  if (!Number.isFinite(scale) || scale <= 0) {
    throw new Error('street.json is missing a valid impedance scale');
  }
  const triangular = (count * (count + 1)) / 2;
  for (const key of ['zself_re', 'zself_im', 'zmutual_re', 'zmutual_im']) {
    if (!Array.isArray(impedances[key]) || impedances[key].length !== triangular) {
      throw new Error(`street.json has an invalid ${key} array`);
    }
  }
  const zselfRe = new Float64Array(count * count);
  const zselfIm = new Float64Array(count * count);
  const zmutualRe = new Float64Array(count * count);
  const zmutualIm = new Float64Array(count * count);
  const factor = 1 / scale;
  let k = 0;
  for (let i = 0; i < count; i += 1) {
    for (let j = i; j < count; j += 1) {
      const sr = impedances.zself_re[k] * factor;
      const si = impedances.zself_im[k] * factor;
      const mr = impedances.zmutual_re[k] * factor;
      const mi = impedances.zmutual_im[k] * factor;
      zselfRe[i * count + j] = sr;
      zselfRe[j * count + i] = sr;
      zselfIm[i * count + j] = si;
      zselfIm[j * count + i] = si;
      zmutualRe[i * count + j] = mr;
      zmutualRe[j * count + i] = mr;
      zmutualIm[i * count + j] = mi;
      zmutualIm[j * count + i] = mi;
      k += 1;
    }
  }
  return { count, zselfRe, zselfIm, zmutualRe, zmutualIm };
}

/** Precompute the single-phase and three-phase transfer matrices from street.json. */
export function createNetwork(street) {
  const homes = [...(street.homes || [])].sort((a, b) => a.number - b.number);
  const { count, zselfRe, zselfIm, zmutualRe, zmutualIm } = unpackImpedances(street);
  if (homes.length !== count) {
    throw new Error(`street.json has ${homes.length} homes but ${count} impedances`);
  }
  const phases = new Uint8Array(count);
  for (let i = 0; i < count; i += 1) {
    if (homes[i].number !== i + 1) {
      throw new Error('Home numbers must be 1..n in order');
    }
    phases[i] = phaseIndex(homes[i].phase);
  }

  const singleRe = new Float64Array(count * count);
  const singleIm = new Float64Array(count * count);
  for (let i = 0; i < count; i += 1) {
    for (let j = 0; j < count; j += 1) {
      const same = phases[i] === phases[j];
      singleRe[i * count + j] = same
        ? zselfRe[i * count + j]
        : zmutualRe[i * count + j];
      singleIm[i * count + j] = same
        ? zselfIm[i * count + j]
        : zmutualIm[i * count + j];
    }
  }

  const nodes = 3 * count;
  const threeRe = new Float64Array(nodes * nodes);
  const threeIm = new Float64Array(nodes * nodes);
  for (let i = 0; i < count; i += 1) {
    for (let j = 0; j < count; j += 1) {
      const sr = zselfRe[i * count + j];
      const si = zselfIm[i * count + j];
      const mr = zmutualRe[i * count + j];
      const mi = zmutualIm[i * count + j];
      for (let p = 0; p < 3; p += 1) {
        const row = (3 * i + p) * nodes;
        for (let q = 0; q < 3; q += 1) {
          const col = 3 * j + q;
          const same = p === q;
          threeRe[row + col] = same ? sr : mr;
          threeIm[row + col] = same ? si : mi;
        }
      }
    }
  }

  const singleUnitRe = new Float64Array(count);
  const singleUnitIm = new Float64Array(count);
  for (let i = 0; i < count; i += 1) {
    const p = phases[i];
    singleUnitRe[i] = PHASE_UNIT_RE[p];
    singleUnitIm[i] = PHASE_UNIT_IM[p];
  }
  const threeUnitRe = new Float64Array(nodes);
  const threeUnitIm = new Float64Array(nodes);
  for (let i = 0; i < count; i += 1) {
    for (let p = 0; p < 3; p += 1) {
      threeUnitRe[3 * i + p] = PHASE_UNIT_RE[p];
      threeUnitIm[3 * i + p] = PHASE_UNIT_IM[p];
    }
  }

  return {
    n: count,
    nodes,
    homes,
    phases,
    zselfRe,
    zselfIm,
    zmutualRe,
    zmutualIm,
    singleRe,
    singleIm,
    threeRe,
    threeIm,
    singleUnitRe,
    singleUnitIm,
    threeUnitRe,
    threeUnitIm,
  };
}

function solveFlow(size, matrixRe, matrixIm, sourceRe, sourceIm, injection) {
  const vRe = Float64Array.from(sourceRe);
  const vIm = Float64Array.from(sourceIm);
  const nextRe = new Float64Array(size);
  const nextIm = new Float64Array(size);
  const currentRe = new Float64Array(size);
  const currentIm = new Float64Array(size);

  for (let iteration = 0; iteration < MAX_ITERATIONS; iteration += 1) {
    for (let j = 0; j < size; j += 1) {
      const vr = vRe[j];
      const vi = vIm[j];
      const power = injection[j];
      const denominator = vr * vr + vi * vi;
      currentRe[j] = (power * vr) / denominator;
      currentIm[j] = (power * vi) / denominator;
    }
    let maxChange = 0;
    for (let i = 0; i < size; i += 1) {
      const base = i * size;
      let sumRe = 0;
      let sumIm = 0;
      for (let j = 0; j < size; j += 1) {
        const mr = matrixRe[base + j];
        const mi = matrixIm[base + j];
        const ir = currentRe[j];
        const ii = currentIm[j];
        sumRe += mr * ir - mi * ii;
        sumIm += mr * ii + mi * ir;
      }
      const nr = sourceRe[i] + sumRe;
      const ni = sourceIm[i] + sumIm;
      nextRe[i] = nr;
      nextIm[i] = ni;
      const dr = nr - vRe[i];
      const di = ni - vIm[i];
      const change = Math.sqrt(dr * dr + di * di);
      if (change > maxChange) maxChange = change;
    }
    vRe.set(nextRe);
    vIm.set(nextIm);
    if (maxChange <= FIXED_POINT_TOLERANCE) {
      return { re: vRe, im: vIm };
    }
  }
  throw new Error('fixed-point iteration did not converge');
}

/**
 * Solve the exact single-phase flow for arbitrary real net injections.
 *
 * `injection` is an array of length `network.n` in W, positive for export.
 * Returns the voltage magnitude at every home.  This is the shared flow used
 * by the day view for half-hourly demand and solar profiles.
 */
export function solveFlowMagnitudes(
  network,
  injection,
  { busbarVoltage = DEFAULT_BUSBAR_VOLTAGE } = {},
) {
  const count = network.n;
  if (!injection || injection.length !== count) {
    throw new Error(`injection must have length ${count}`);
  }
  const sourceRe = new Float64Array(count);
  const sourceIm = new Float64Array(count);
  for (let i = 0; i < count; i += 1) {
    sourceRe[i] = busbarVoltage * network.singleUnitRe[i];
    sourceIm[i] = busbarVoltage * network.singleUnitIm[i];
  }
  const voltage = solveFlow(
    count,
    network.singleRe,
    network.singleIm,
    sourceRe,
    sourceIm,
    injection,
  );
  const result = new Float64Array(count);
  for (let i = 0; i < count; i += 1) {
    result[i] = Math.hypot(voltage.re[i], voltage.im[i]);
  }
  return result;
}

/**
 * Solve the exact fixed-point flow for all homes.
 *
 * `roofs` is a 0/1 mask of length 55 or an iterable of 1-based home numbers.
 * Returns a Float64Array of voltage magnitudes, one per home.  With
 * `threePhase` true each roof's power is split equally over the three phases,
 * the load stays on the home's own phase, and the returned value is the
 * highest of the three phase voltages at each home.
 */
export function solveVoltages(
  network,
  roofs,
  {
    busbarVoltage = DEFAULT_BUSBAR_VOLTAGE,
    roofPower = DEFAULT_ROOF_POWER,
    load = DEFAULT_LOAD,
    threePhase = false,
  } = {},
) {
  const count = network.n;
  const mask = roofsToMask(roofs, count);
  if (threePhase) {
    const size = network.nodes;
    const sourceRe = new Float64Array(size);
    const sourceIm = new Float64Array(size);
    for (let i = 0; i < size; i += 1) {
      sourceRe[i] = busbarVoltage * network.threeUnitRe[i];
      sourceIm[i] = busbarVoltage * network.threeUnitIm[i];
    }
    const injection = new Float64Array(size);
    const share = roofPower / 3;
    for (let home = 0; home < count; home += 1) {
      const value = mask[home] ? share : 0;
      const base = 3 * home;
      injection[base] = value;
      injection[base + 1] = value;
      injection[base + 2] = value;
      injection[base + network.phases[home]] -= load;
    }
    const voltage = solveFlow(
      size,
      network.threeRe,
      network.threeIm,
      sourceRe,
      sourceIm,
      injection,
    );
    const result = new Float64Array(count);
    for (let home = 0; home < count; home += 1) {
      const base = 3 * home;
      let highest = 0;
      for (let p = 0; p < 3; p += 1) {
        const magnitude = Math.hypot(voltage.re[base + p], voltage.im[base + p]);
        if (magnitude > highest) highest = magnitude;
      }
      result[home] = highest;
    }
    return result;
  }

  const sourceRe = new Float64Array(count);
  const sourceIm = new Float64Array(count);
  for (let i = 0; i < count; i += 1) {
    sourceRe[i] = busbarVoltage * network.singleUnitRe[i];
    sourceIm[i] = busbarVoltage * network.singleUnitIm[i];
  }
  const injection = new Float64Array(count);
  for (let home = 0; home < count; home += 1) {
    injection[home] = (mask[home] ? roofPower : 0) - load;
  }
  const voltage = solveFlow(
    count,
    network.singleRe,
    network.singleIm,
    sourceRe,
    sourceIm,
    injection,
  );
  const result = new Float64Array(count);
  for (let home = 0; home < count; home += 1) {
    result[home] = Math.hypot(voltage.re[home], voltage.im[home]);
  }
  return result;
}

/** Summarize the highest voltage, its home index, and the over-limit homes. */
export function summarizeVoltages(voltages, limit = 253) {
  let maxVoltage = -Infinity;
  let highestIndex = -1;
  const overLimit = [];
  for (let i = 0; i < voltages.length; i += 1) {
    const value = voltages[i];
    if (value > maxVoltage) {
      maxVoltage = value;
      highestIndex = i;
    }
    if (value > limit + 1e-9) overLimit.push(i);
  }
  return { maxVoltage, highestIndex, overLimit };
}

/** Deterministic seeded shuffle of 1..count (mulberry32 and Fisher-Yates). */
export function seededShuffle(seed = 55, count = 55) {
  let state = seed >>> 0;
  const next = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const order = new Array(count);
  for (let i = 0; i < count; i += 1) order[i] = i + 1;
  for (let i = count - 1; i > 0; i -= 1) {
    const j = Math.floor(next() * (i + 1));
    const swap = order[i];
    order[i] = order[j];
    order[j] = swap;
  }
  return order;
}
