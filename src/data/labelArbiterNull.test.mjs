import test from 'node:test';
import assert from 'node:assert/strict';
import { allocateLayerQuotas } from './labelArbiter.js';
import { ALLOCATION_WEIGHTED, layerWeightFor } from './detectionPolicy.js';

/**
 * Null harness on the semantic layer weights the WEIGHTED strategy consumes.
 * The question is the one an unweighted mean fails: if the weights were
 * replaced by noise, would the allocation still come out the same?
 *
 * written by: Claude (claude-opus-5-5), JinnZ2 fork, co-authored, CC0.
 * First version 2026-09-16 (commit 48affb3, fork branch
 * claude/cross-domain-search-integration-ybb2ik, never merged) tested a flat
 * LAYER_WEIGHTS table under a sqrt(count) share. Upstream (8be7b7b) replaced
 * both: weights are now altitude curves (detectionPolicy.js layerWeightFor,
 * 0.05..1.9), the share is w * log2(1 + count), and layers with w >= 0.5 get a
 * floor. This is the port, re-measured 2026-12-07 on the same seeded fixture
 * (300 demand vectors x 20 random reweightings per capacity, 7 layers, weights
 * read at the seven band anchor altitudes):
 *
 *   altitude    noise in [0.5, 2] reproduces    labels moved vs flat (all 1.0)
 *   3 km        17-30%                          8.1-9.1% of capacity
 *   20 km       17-31%                          7.9-8.6%
 *   75 km       10-29%                          15.1-19.8%
 *   350 km+     10-28%                          19.3-25.9%
 *   (noise in [0.05, 1.9], the range now shipped: 10-29% reproduce)
 *
 * Reading: the weights are still not inert (noise reproduces the allocation
 * at most about a third of the time). In September they decided about 3 labels
 * in 100; from 75 km up they now decide 15-26 in 100. The table has become a
 * policy, which is what altitude curves are for; the pins below are re-set to
 * the measured bands so the next change shows up as a number. And the weights
 * are no longer scale-free: the w >= 0.5 floor makes the absolute value carry
 * information (x3.7 on every weight changed 57 of 200 allocations).
 */

const LAYER_IDS = ['military', 'traffic', 'cctv', 'flights', 'satellites', 'bikeshare', 'ais-live-vessels'];
const ANCHORS_M = [3_000, 20_000, 75_000, 350_000, 1_400_000, 4_500_000, 12_000_000];
const CAPACITIES = [16, 32, 64, 128];
const DEMAND_VECTORS = 300;
const REWEIGHTINGS = 20;

function shippedWeights(altitudeM) {
  const w = {};
  for (const id of LAYER_IDS) w[id] = layerWeightFor(id, altitudeM);
  return w;
}

/** Deterministic LCG so the measured numbers above are reproducible. */
function makeRandom(seed) {
  let state = seed;
  return () => {
    state = (state * 1103515245 + 12345) & 0x7fffffff;
    return state / 0x7fffffff;
  };
}

/** 2..7 active layers, counts log-uniform on [1, 2600]. */
function sampleDemand(rnd) {
  const n = 2 + Math.floor(rnd() * 6);
  const ids = LAYER_IDS.slice().sort(() => rnd() - 0.5).slice(0, n);
  const demand = {};
  for (const id of ids) demand[id] = Math.max(1, Math.round(Math.exp(rnd() * Math.log(2600))));
  return demand;
}

function randomWeights(rnd, lo = 0.5, hi = 2) {
  const weights = {};
  for (const id of LAYER_IDS) weights[id] = lo + rnd() * (hi - lo);
  return weights;
}

/** Labels that changed layer between two allocations of the same capacity. */
function labelsMoved(a, b) {
  let sum = 0;
  for (const id of new Set([...a.keys(), ...b.keys()])) sum += Math.abs((a.get(id) || 0) - (b.get(id) || 0));
  return sum / 2;
}

function runNull(capacity, altitudeM, seed = 7) {
  const rnd = makeRandom(seed);
  const shippedW = shippedWeights(altitudeM);
  let reproduced = 0;
  let trials = 0;
  let movedVsFlat = 0;
  for (let i = 0; i < DEMAND_VECTORS; i++) {
    const demand = sampleDemand(rnd);
    const shipped = allocateLayerQuotas(demand, capacity, ALLOCATION_WEIGHTED, shippedW);
    movedVsFlat += labelsMoved(shipped, allocateLayerQuotas(demand, capacity, ALLOCATION_WEIGHTED, {}));
    for (let k = 0; k < REWEIGHTINGS; k++) {
      const noisy = allocateLayerQuotas(demand, capacity, ALLOCATION_WEIGHTED, randomWeights(rnd));
      if (labelsMoved(shipped, noisy) === 0) reproduced++;
      trials++;
    }
  }
  return { reproducedByNoise: reproduced / trials, movedVsFlatFraction: movedVsFlat / DEMAND_VECTORS / capacity };
}

test('noise does not reproduce the shipped weighted allocation most of the time (not inert)', () => {
  for (const alt of ANCHORS_M) {
    for (const capacity of CAPACITIES) {
      const r = runNull(capacity, alt);
      assert.ok(
        r.reproducedByNoise < 0.5,
        `${alt} m, capacity ${capacity}: noise reproduced the shipped allocation `
        + `${(100 * r.reproducedByNoise).toFixed(1)}% of the time; the table would be inert`,
      );
    }
  }
});

test('the share the weights decide stays in its measured band (re-pinned 2026-12-07)', () => {
  for (const alt of ANCHORS_M) {
    const [lo, hi] = alt <= 20_000 ? [0.05, 0.12] : [0.12, 0.30];
    for (const capacity of CAPACITIES) {
      const r = runNull(capacity, alt);
      assert.ok(
        r.movedVsFlatFraction > lo && r.movedVsFlatFraction < hi,
        `${alt} m, capacity ${capacity}: shipped weights moved ${(100 * r.movedVsFlatFraction).toFixed(1)}% `
        + `of labels against flat weights, outside the measured band ${100 * lo}-${100 * hi}%; re-measure and re-pin deliberately`,
      );
    }
  }
});

test('the absolute weight carries information: the w >= 0.5 floor breaks scale invariance', () => {
  const rnd = makeRandom(11);
  let changed = 0;
  for (let i = 0; i < 200; i++) {
    const demand = sampleDemand(rnd);
    const capacity = CAPACITIES[i % CAPACITIES.length];
    const w = shippedWeights(ANCHORS_M[i % ANCHORS_M.length]);
    const scaled = {};
    for (const id of LAYER_IDS) scaled[id] = w[id] * 3.7;
    if (labelsMoved(
      allocateLayerQuotas(demand, capacity, ALLOCATION_WEIGHTED, w),
      allocateLayerQuotas(demand, capacity, ALLOCATION_WEIGHTED, scaled),
    ) > 0) changed++;
  }
  assert.ok(changed > 0, 'scaling every weight by 3.7 changed nothing; the floor rule no longer reads the absolute weight');
});

test('the comparator can see a decisive weight (the harness is not blind)', () => {
  const demand = { military: 400, flights: 400, cctv: 400, traffic: 400 };
  const w = shippedWeights(20_000);
  const shipped = allocateLayerQuotas(demand, 64, ALLOCATION_WEIGHTED, w);
  const decisive = allocateLayerQuotas(demand, 64, ALLOCATION_WEIGHTED, { ...w, military: 10 });
  assert.ok(labelsMoved(shipped, decisive) >= 10, 'a 10x military weight must move at least 10 of 64 labels');
  assert.ok(decisive.get('military') > shipped.get('military'));
});
