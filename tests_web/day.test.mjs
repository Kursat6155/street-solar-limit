import assert from 'node:assert/strict';
import { readFileSync, statSync } from 'node:fs';
import { test } from 'node:test';

import { createNetwork } from '../web/js/model.mjs';
import { computeDay, HALF_HOURS_PER_DAY } from '../web/js/day.mjs';

const street = JSON.parse(readFileSync(new URL('../web/street.json', import.meta.url), 'utf8'));
const dayData = JSON.parse(readFileSync(new URL('../web/day.json', import.meta.url), 'utf8'));
const fixture = JSON.parse(
  readFileSync(new URL('./day_fixture.json', import.meta.url), 'utf8'),
);
const network = createNetwork(street);
const hardest = dayData.days.find((day) => day.id === 'hardest');

test('day.json is compact and carries four labelled days and year medians', () => {
  const size = statSync(new URL('../web/day.json', import.meta.url)).size;
  assert.ok(size < 120_000, `day.json is ${size} bytes`);
  assert.deepEqual(
    dayData.days.map((day) => day.name),
    ['Sunniest day', 'Ordinary summer day', 'Hardest day', 'Dark winter day'],
  );
  assert.equal(dayData.days.length, 4);
  for (const day of dayData.days) {
    assert.equal(day.roof_w.length, HALF_HOURS_PER_DAY);
    assert.equal(day.load_10w.length, HALF_HOURS_PER_DAY);
    assert.ok(day.load_10w.every((row) => row.length === 55));
    assert.ok(day.load_10w.flat().every((value) => Number.isInteger(value)));
  }
  assert.deepEqual(
    Object.keys(dayData.year.medians).sort(),
    ['235', '240.18', '242.5', '245', '247.5', '250'],
  );
});

test('hardest day matches the Python fixture within the stated tolerances', () => {
  assert.ok(hardest);
  assert.equal(hardest.date, fixture.date);
  assert.equal(fixture.cases.length, 5);
  for (const item of fixture.cases) {
    const result = computeDay(network, hardest, item.rule, {
      busbarVoltage: item.busbar_voltage_v,
    });
    assert.equal(result.power.length, HALF_HOURS_PER_DAY);
    let worstPower = 0;
    let worstVoltage = 0;
    let worstNoTrim = 0;
    let lostWh = 0;
    for (let hour = 0; hour < HALF_HOURS_PER_DAY; hour += 1) {
      const available = hardest.roof_w[hour];
      for (let home = 0; home < 55; home += 1) {
        const difference = Math.abs(result.power[hour][home] - item.power_w[hour][home]);
        if (difference > worstPower) worstPower = difference;
        lostWh += (available - result.power[hour][home]) * 0.5;
      }
      worstVoltage = Math.max(
        worstVoltage,
        Math.abs(result.maxVoltage[hour] - item.max_voltage_v[hour]),
      );
      worstNoTrim = Math.max(
        worstNoTrim,
        Math.abs(result.noTrimMaxVoltage[hour] - item.no_trim_max_voltage_v[hour]),
      );
    }
    assert.ok(
      worstPower <= 1,
      `${item.rule} at ${item.busbar_voltage_v} V differs by ${worstPower} W`,
    );
    assert.ok(
      worstVoltage < 0.001,
      `${item.rule} at ${item.busbar_voltage_v} V differs by ${worstVoltage} V`,
    );
    assert.ok(worstNoTrim < 0.001, `no-trimming voltage differs by ${worstNoTrim} V`);
    assert.ok(Math.abs(result.lowestVoltage - item.lowest_voltage_v) < 0.001);
    assert.ok(Math.abs(result.totalLossPct - item.lost_pct) < 0.02);
    assert.ok(Math.abs(lostWh / 1000 - item.lost_kwh) < 0.05);
    for (let home = 0; home < 55; home += 1) {
      assert.ok(Math.abs(result.homeLossPct[home] - item.home_loss_pct[home]) < 0.05);
    }
    assert.equal(result.trimmedHalfHours, item.trimmed_half_hours);
    if (item.rule === 'none') {
      assert.equal(result.totalLossPct, 0);
      assert.equal(result.overLimitHalfHours, 0);
      for (let hour = 0; hour < HALF_HOURS_PER_DAY; hour += 1) {
        assert.ok(result.power[hour].every((value) => value === hardest.roof_w[hour]));
      }
    }
  }
});

test('energy totals add up across all homes and half hours', () => {
  const result = computeDay(network, hardest, 'local', { busbarVoltage: 245 });
  const availablePerHomeWh = hardest.roof_w.reduce((sum, value) => sum + value * 0.5, 0);
  const totalAvailableWh = availablePerHomeWh * 55;
  let lostWh = 0;
  for (let hour = 0; hour < HALF_HOURS_PER_DAY; hour += 1) {
    for (let home = 0; home < 55; home += 1) {
      lostWh += (hardest.roof_w[hour] - result.power[hour][home]) * 0.5;
    }
  }
  const lostPct = (100 * lostWh) / totalAvailableWh;
  assert.ok(Math.abs(lostPct - result.totalLossPct) < 1e-9);
  assert.ok(Math.abs(result.totalLossPct - fixture.cases[0].lost_pct) < 0.02);
  assert.ok(result.mostTrimmingHour >= 0 && result.mostTrimmingHour < 48);
});
