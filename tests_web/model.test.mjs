import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import {
  createNetwork,
  maskForHomes,
  seededShuffle,
  solveVoltages,
  summarizeVoltages,
} from '../web/js/model.mjs';

const street = JSON.parse(readFileSync(new URL('../web/street.json', import.meta.url), 'utf8'));
const fixture = JSON.parse(readFileSync(new URL('./fixture.json', import.meta.url), 'utf8'));
const network = createNetwork(street);

test('JavaScript voltages match the Python fixture within 0.001 V', () => {
  assert.equal(fixture.cases.length, 6);
  for (const item of fixture.cases) {
    const voltages = solveVoltages(network, maskForHomes(item.homes, fixture.homes), {
      busbarVoltage: item.busbar_voltage_v,
      roofPower: item.roof_power_w,
      load: item.load_w,
      threePhase: item.three_phase,
    });
    assert.equal(voltages.length, item.expected_per_home_v.length, item.name);
    let worst = 0;
    for (let i = 0; i < voltages.length; i += 1) {
      const difference = Math.abs(voltages[i] - item.expected_per_home_v[i]);
      if (difference > worst) worst = difference;
    }
    assert.ok(worst < 0.001, `${item.name} differs by ${worst} V`);
  }
});

test('the worst-seven and best-51 presets behave as published', () => {
  const worst = street.presets.worst_seven;
  const best = street.presets.best_51;
  assert.equal(worst.homes.length, 7);
  assert.equal(best.homes.length, 51);

  const worstSummary = summarizeVoltages(
    solveVoltages(network, maskForHomes(worst.homes, 55)),
    fixture.limit_v,
  );
  assert.ok(worstSummary.maxVoltage > fixture.limit_v);
  assert.ok(Math.abs(worstSummary.maxVoltage - worst.max_voltage_v) < 0.001);
  assert.ok(Math.abs(worstSummary.maxVoltage - 253.8836) < 0.001);

  const bestSummary = summarizeVoltages(
    solveVoltages(network, maskForHomes(best.homes, 55)),
    fixture.limit_v,
  );
  assert.ok(bestSummary.maxVoltage <= fixture.limit_v);
  assert.ok(Math.abs(bestSummary.maxVoltage - best.max_voltage_v) < 0.001);
  assert.ok(Math.abs(bestSummary.maxVoltage - 252.8896) < 0.001);
  assert.equal(bestSummary.overLimit.length, 0);
});

test('seeded shuffle is reproducible and returns every home once', () => {
  const first = seededShuffle(55);
  const second = seededShuffle(55);
  const other = seededShuffle(56);
  assert.deepEqual(first, second);
  assert.notDeepEqual(first, other);
  assert.equal(first.length, 55);
  assert.deepEqual([...first].sort((a, b) => a - b), Array.from({ length: 55 }, (_, i) => i + 1));

  assert.deepEqual(seededShuffle(55, 8), [3, 2, 6, 1, 8, 5, 7, 4]);
  assert.deepEqual(first.slice(0, 8), [35, 9, 11, 22, 40, 44, 42, 34]);
});
