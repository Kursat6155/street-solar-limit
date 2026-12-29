// Pure day simulation functions for the street solar browser page.
// No DOM access here: every function can be tested in Node.

import { solveFlowMagnitudes } from './model.mjs';

export const DAY_LIMIT_V = 253;
export const LOCAL_TOLERANCE_V = 1e-4;
export const LOCAL_MAX_OUTER = 40;
export const LOCAL_MAX_SWEEPS = 400;
export const EQUAL_ITERATIONS = 22;
export const TRIMMED_THRESHOLD_W = 0.05;
export const HALF_HOURS_PER_DAY = 48;

const RULES = new Set(['none', 'local', 'equal']);

/** Build the local-trim linear response columns for a busbar voltage. */
export function buildLocalModel(network, busbarVoltage = 245) {
  const n = network.n;
  const scale = 1 / (busbarVoltage * 1.03);
  const columns = new Array(n);
  const diagonal = new Float64Array(n);
  for (let inject = 0; inject < n; inject += 1) {
    const column = new Float64Array(n);
    const uiRe = network.singleUnitRe[inject];
    const uiIm = network.singleUnitIm[inject];
    for (let response = 0; response < n; response += 1) {
      const ujRe = network.singleUnitRe[response];
      const ujIm = network.singleUnitIm[response];
      const denom = ujRe * ujRe + ujIm * ujIm;
      // ratio = u_inject / u_response
      const ratioRe = (uiRe * ujRe + uiIm * ujIm) / denom;
      const ratioIm = (uiIm * ujRe - uiRe * ujIm) / denom;
      const index = response * n + inject;
      const mr = network.singleRe[index];
      const mi = network.singleIm[index];
      column[response] = (mr * ratioRe - mi * ratioIm) * scale;
    }
    columns[inject] = column;
    diagonal[inject] = column[inject];
  }
  return { columns, diagonal };
}

function availableVector(n, roofPower) {
  const available = new Float64Array(n);
  available.fill(roofPower);
  return available;
}

function loadVector(day, hour) {
  const row = day.load_10w[hour];
  const load = new Float64Array(row.length);
  for (let i = 0; i < row.length; i += 1) load[i] = row[i] * 10;
  return load;
}

function flowFor(network, available, load, scale, busbarVoltage) {
  const n = available.length;
  const injection = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    injection[i] = available[i] * scale - load[i];
  }
  return solveFlowMagnitudes(network, injection, { busbarVoltage });
}

function maxOf(values) {
  let best = -Infinity;
  for (let i = 0; i < values.length; i += 1) {
    if (values[i] > best) best = values[i];
  }
  return best;
}

function trimLocalHour(
  network,
  available,
  load,
  {
    busbarVoltage,
    limit,
    tolerance,
    maxOuter,
    maxSweeps,
    localModel,
    noTrimMaxVoltage,
  },
) {
  const n = network.n;
  const p = Float64Array.from(available);
  const residual = new Float64Array(n);
  let voltage = null;
  let voltageMax = 0;

  for (let outer = 0; outer < maxOuter; outer += 1) {
    const injection = new Float64Array(n);
    for (let i = 0; i < n; i += 1) injection[i] = p[i] - load[i];
    voltage = solveFlowMagnitudes(network, injection, { busbarVoltage });
    voltageMax = maxOf(voltage);

    let lastBad = 0;
    for (let i = 0; i < n; i += 1) {
      const value = voltage[i] - limit;
      residual[i] = value;
      if (p[i] > 0.5 && value > lastBad) lastBad = value;
      if (available[i] - p[i] > 0.5) {
        const room = -value;
        if (room > lastBad) lastBad = room;
      }
    }
    if (lastBad < tolerance) {
      return { power: p, voltages: voltage, maxVoltage: voltageMax, noTrimMaxVoltage };
    }

    const q = Float64Array.from(p);
    for (let sweep = 0; sweep < maxSweeps; sweep += 1) {
      let step = 0;
      for (let i = 0; i < n; i += 1) {
        let updated = q[i] - residual[i] / localModel.diagonal[i];
        if (updated < 0) updated = 0;
        else if (updated > available[i]) updated = available[i];
        const delta = updated - q[i];
        if (delta !== 0) {
          q[i] = updated;
          const column = localModel.columns[i];
          for (let j = 0; j < n; j += 1) residual[j] += delta * column[j];
          const magnitude = Math.abs(delta);
          if (magnitude > step) step = magnitude;
        }
      }
      if (step < 0.01) break;
    }
    p.set(q);
  }
  throw new Error('local trimming did not converge');
}

function trimEqualHour(
  network,
  available,
  load,
  { busbarVoltage, limit, iterations },
) {
  const n = network.n;
  const fullVoltage = flowFor(network, available, load, 1, busbarVoltage);
  const fullMax = maxOf(fullVoltage);
  if (fullMax <= limit) {
    return {
      power: Float64Array.from(available),
      voltages: fullVoltage,
      maxVoltage: fullMax,
      noTrimMaxVoltage: fullMax,
    };
  }
  let low = 0;
  let high = 1;
  for (let iteration = 0; iteration < iterations; iteration += 1) {
    const middle = 0.5 * (low + high);
    const voltage = flowFor(network, available, load, middle, busbarVoltage);
    if (maxOf(voltage) > limit) high = middle;
    else low = middle;
  }
  const power = new Float64Array(n);
  for (let i = 0; i < n; i += 1) power[i] = available[i] * low;
  const voltage = flowFor(network, power, load, 1, busbarVoltage);
  return {
    power,
    voltages: voltage,
    maxVoltage: maxOf(voltage),
    noTrimMaxVoltage: fullMax,
  };
}

/**
 * Solve one half hour of one day with no trimming, local trimming, or equal cut.
 *
 * `day` has `roof_w` (48 roof powers in W) and `load_10w` (48 x 55 integers
 * in units of 10 W).  Returns trimmed power, voltages, and the no-trimming
 * highest voltage for the same half hour.
 */
export function computeHour(
  network,
  day,
  hour,
  rule,
  {
    busbarVoltage = 245,
    limit = DAY_LIMIT_V,
    tolerance = LOCAL_TOLERANCE_V,
    maxOuter = LOCAL_MAX_OUTER,
    maxSweeps = LOCAL_MAX_SWEEPS,
    iterations = EQUAL_ITERATIONS,
    localModel = null,
  } = {},
) {
  if (!RULES.has(rule)) throw new Error(`Unknown rule: ${rule}`);
  if (!Number.isInteger(hour) || hour < 0 || hour >= HALF_HOURS_PER_DAY) {
    throw new Error(`Hour must be an integer from 0 to 47, got ${hour}`);
  }
  const n = network.n;
  const available = availableVector(n, Number(day.roof_w[hour]));
  const load = loadVector(day, hour);

  if (rule === 'none') {
    const voltage = flowFor(network, available, load, 1, busbarVoltage);
    const fullMax = maxOf(voltage);
    return {
      power: Float64Array.from(available),
      voltages: voltage,
      maxVoltage: fullMax,
      noTrimMaxVoltage: fullMax,
    };
  }
  if (rule === 'local') {
    const model = localModel || buildLocalModel(network, busbarVoltage);
    const noTrimVoltage = flowFor(network, available, load, 1, busbarVoltage);
    const noTrimMaxVoltage = maxOf(noTrimVoltage);
    if (noTrimMaxVoltage - limit < tolerance) {
      return {
        power: Float64Array.from(available),
        voltages: noTrimVoltage,
        maxVoltage: noTrimMaxVoltage,
        noTrimMaxVoltage,
      };
    }
    return trimLocalHour(network, available, load, {
      busbarVoltage,
      limit,
      tolerance,
      maxOuter,
      maxSweeps,
      localModel: model,
      noTrimMaxVoltage,
    });
  }
  return trimEqualHour(network, available, load, {
    busbarVoltage,
    limit,
    iterations,
  });
}

/**
 * Solve one full day (48 half hours, 55 homes) and summarize its energy.
 *
 * The output includes per-home loss percentages, total loss, worst home,
 * half hours with trimming (or over the limit without trimming), lowest
 * voltage, and the half hour with the most trimming (13:00 if none).
 */
export function computeDay(network, day, rule, options = {}) {
  if (!RULES.has(rule)) throw new Error(`Unknown rule: ${rule}`);
  const busbarVoltage = options.busbarVoltage ?? 245;
  const limit = options.limit ?? DAY_LIMIT_V;
  const tolerance = options.tolerance ?? LOCAL_TOLERANCE_V;
  const maxOuter = options.maxOuter ?? LOCAL_MAX_OUTER;
  const maxSweeps = options.maxSweeps ?? LOCAL_MAX_SWEEPS;
  const iterations = options.iterations ?? EQUAL_ITERATIONS;
  const localModel =
    rule === 'local' ? buildLocalModel(network, busbarVoltage) : null;

  const n = network.n;
  const power = new Array(HALF_HOURS_PER_DAY);
  const voltages = new Array(HALF_HOURS_PER_DAY);
  const maxVoltage = new Float64Array(HALF_HOURS_PER_DAY);
  const noTrimMaxVoltage = new Float64Array(HALF_HOURS_PER_DAY);
  const lossesW = new Float64Array(n);
  const hourLossW = new Float64Array(HALF_HOURS_PER_DAY);
  const trimmedHours = new Uint8Array(HALF_HOURS_PER_DAY);
  let lowestVoltage = Infinity;
  let lowestHour = 0;
  let lowestHome = 0;
  let availablePerHome = 0;
  let trimmedHalfHours = 0;

  for (let hour = 0; hour < HALF_HOURS_PER_DAY; hour += 1) {
    const result = computeHour(network, day, hour, rule, {
      busbarVoltage,
      limit,
      tolerance,
      maxOuter,
      maxSweeps,
      iterations,
      localModel,
    });
    const available = Number(day.roof_w[hour]);
    availablePerHome += available;
    power[hour] = result.power;
    voltages[hour] = result.voltages;
    maxVoltage[hour] = result.maxVoltage;
    noTrimMaxVoltage[hour] = result.noTrimMaxVoltage;
    let anyTrimmed = false;
    let hourLoss = 0;
    for (let home = 0; home < n; home += 1) {
      const lost = available - result.power[home];
      if (lost > TRIMMED_THRESHOLD_W) anyTrimmed = true;
      hourLoss += lost;
      lossesW[home] += lost;
      if (result.voltages[home] < lowestVoltage) {
        lowestVoltage = result.voltages[home];
        lowestHour = hour;
        lowestHome = home;
      }
    }
    hourLossW[hour] = hourLoss;
    if (anyTrimmed) {
      trimmedHours[hour] = 1;
      trimmedHalfHours += 1;
    }
  }

  const homeLossPct = new Float64Array(n);
  let worstHomeIndex = 0;
  let worstHomeLossPct = -Infinity;
  let totalLossW = 0;
  for (let home = 0; home < n; home += 1) {
    const pct = availablePerHome > 0 ? (100 * lossesW[home]) / availablePerHome : 0;
    homeLossPct[home] = pct;
    totalLossW += lossesW[home];
    if (pct > worstHomeLossPct) {
      worstHomeLossPct = pct;
      worstHomeIndex = home;
    }
  }
  const totalAvailableW = availablePerHome * n;
  const totalLossPct =
    totalAvailableW > 0 ? (100 * totalLossW) / totalAvailableW : 0;

  let overLimitHalfHours = 0;
  for (let hour = 0; hour < HALF_HOURS_PER_DAY; hour += 1) {
    if (maxVoltage[hour] > limit) overLimitHalfHours += 1;
  }

  let mostTrimmingHour = 26;
  let mostTrimmingW = 0;
  for (let hour = 0; hour < HALF_HOURS_PER_DAY; hour += 1) {
    if (hourLossW[hour] > mostTrimmingW) {
      mostTrimmingW = hourLossW[hour];
      mostTrimmingHour = hour;
    }
  }
  if (mostTrimmingW <= TRIMMED_THRESHOLD_W) mostTrimmingHour = 26;

  return {
    rule,
    busbarVoltage,
    limit,
    power,
    voltages,
    maxVoltage,
    noTrimMaxVoltage,
    hourLossW,
    trimmedHours,
    homeLossPct,
    totalLossPct,
    worstHomeIndex,
    worstHomeLossPct: Math.max(0, worstHomeLossPct),
    trimmedHalfHours,
    overLimitHalfHours,
    lowestVoltage,
    lowestHour,
    lowestHome,
    mostTrimmingHour,
  };
}

/** Return the share of available power a home still gives at one half hour. */
export function powerShare(day, result, hour, home) {
  const available = Number(day.roof_w[hour]);
  if (!(available > 0)) return 1;
  return result.power[hour][home] / available;
}
