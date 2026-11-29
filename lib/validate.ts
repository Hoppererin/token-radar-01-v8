// Token Radar v8 — the held-out validation, run at runtime from the snapshot.
//
// Three protocols, all on the same metric (median absolute log error of
// ln market cap), all fitted on train rows only:
//
//   5-fold CV x 5 seeds, stratified by coarsened category (25 fits)
//   walk-forward: dated rows only, oldest 70% train, newest 30% test (1 fit)
//   30 blind splits: a 17-protocol stratified holdout, seeds 0-29 (30 fits)
//   plus the frozen seed-999 blind split, for continuity
//
// The walk-forward and the blind splits are the two HELD-OUT validations
// (validation x2); the CV is the third. Each is reported with a 95%
// interval, so the dashboard shows not just a number but how much it
// moves. The 90th percentile of the blind |log errors| sets the board's
// plausible range: implied / factor to implied x factor, an
// order-of-magnitude band. A deterministic seeded shuffle makes every run
// byte-identical.

import {
  blendPredict,
  coarsenedCategory,
  compsOf,
  fitBlend,
  median,
  medianAbsLogErr,
  quantileSorted,
} from './model.ts';
import type { BlendFit, Snapshot, SnapshotProtocol, Validation } from './model.ts';

/** A small deterministic PRNG (mulberry32). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A seeded shuffle of an array (Fisher-Yates), returning a new array. */
export function seededShuffle<T>(items: T[], seed: number): T[] {
  const out = [...items];
  const rand = mulberry32(seed);
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const tmp = out[i]!;
    out[i] = out[j]!;
    out[j] = tmp;
  }
  return out;
}

/** Stratified 5-fold assignment: within each stratum, deal shuffled rows round-robin across 5 folds. */
export function stratifiedFolds(n: number, strata: string[], seed: number): number[][] {
  const folds: number[][] = [[], [], [], [], []];
  const byStratum = new Map<string, number[]>();
  for (let i = 0; i < n; i++) {
    const s = strata[i]!;
    const arr = byStratum.get(s) ?? [];
    arr.push(i);
    byStratum.set(s, arr);
  }
  for (const [, idxs] of [...byStratum.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1))) {
    const shuffled = seededShuffle(idxs, seed * 7919 + idxs.length * 131 + idxs[0]!);
    shuffled.forEach((idx, k) => folds[k % 5]!.push(idx));
  }
  return folds;
}

/** A stratified holdout of `testN` rows: within each stratum, take a proportional share, adjusted to hit testN exactly. */
export function stratifiedHoldout(n: number, strata: string[], testN: number, seed: number): { train: number[]; test: number[] } {
  const byStratum = new Map<string, number[]>();
  for (let i = 0; i < n; i++) {
    const s = strata[i]!;
    const arr = byStratum.get(s) ?? [];
    arr.push(i);
    byStratum.set(s, arr);
  }
  const test: number[] = [];
  const entries = [...byStratum.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1));
  const want = new Map<string, number>();
  let total = 0;
  for (const [s, idxs] of entries) {
    const w = Math.round((testN * idxs.length) / n);
    want.set(s, w);
    total += w;
  }
  // Adjust to hit testN exactly, taking from / giving to the largest strata first.
  const sorted = [...entries].sort((a, b) => b[1].length - a[1].length);
  let k = 0;
  while (total > testN && k < sorted.length) {
    const s = sorted[k]![0];
    if ((want.get(s) ?? 0) > 0) {
      want.set(s, (want.get(s) ?? 0) - 1);
      total--;
    }
    k = (k + 1) % sorted.length;
  }
  k = 0;
  while (total < testN && k < sorted.length * 4) {
    const s = sorted[k % sorted.length]![0];
    const idxs = byStratum.get(s)!;
    if ((want.get(s) ?? 0) < idxs.length) {
      want.set(s, (want.get(s) ?? 0) + 1);
      total++;
    }
    k++;
  }
  for (const [s, idxs] of entries) {
    const shuffled = seededShuffle(idxs, seed * 104729 + idxs.length * 17 + idxs[0]!);
    test.push(...shuffled.slice(0, want.get(s) ?? 0));
  }
  const testSet = new Set(test);
  const train: number[] = [];
  for (let i = 0; i < n; i++) if (!testSet.has(i)) train.push(i);
  return { train, test };
}

/** A bootstrap 95% interval for a median: resample the values, take the 2.5th and 97.5th percentiles of the resampled medians. */
export function bootstrapMedianCI(values: number[], resamples: number, seed: number): [number, number] {
  const rand = mulberry32(seed);
  const meds: number[] = [];
  const n = values.length;
  for (let r = 0; r < resamples; r++) {
    const sample: number[] = [];
    for (let i = 0; i < n; i++) sample.push(values[Math.floor(rand() * n)]!);
    meds.push(median(sample));
  }
  meds.sort((a, b) => a - b);
  return [quantileSorted(meds, 0.025), quantileSorted(meds, 0.975)];
}

/** Fit the blend on `train` rows and return its median absolute log error on `test` rows. */
function fitAndScore(train: SnapshotProtocol[], test: SnapshotProtocol[], asOf: string): { med: number; absErrs: number[]; pctErrs: number[] } {
  const yTrain = train.map((p) => Math.log(p.mcap_usd!));
  const yTest = test.map((p) => Math.log(p.mcap_usd!));
  const fit: BlendFit = fitBlend(train, yTrain, asOf);
  const pred = test.map((p) => blendPredict(fit, p));
  const absErrs = yTest.map((v, i) => Math.abs(pred[i]! - v));
  const pctErrs = yTest.map((v, i) => Math.exp(pred[i]! - v) - 1);
  return { med: median(absErrs), absErrs, pctErrs };
}

/** Run the full validation protocol on the snapshot's comps. Deterministic. */
export function runValidation(snapshot: Snapshot): Validation {
  const comps = compsOf(snapshot);
  const asOf = snapshot.as_of;
  const strata = coarsenedCategory(comps);
  const y = comps.map((p) => Math.log(p.mcap_usd!));

  // ---- 5-fold CV x 5 seeds ----
  const foldMedians: number[] = [];
  const seedMeans: number[] = [];
  for (let seed = 0; seed < 5; seed++) {
    const folds = stratifiedFolds(comps.length, strata, seed);
    const perSeed: number[] = [];
    for (let f = 0; f < 5; f++) {
      const testIdx = folds[f]!;
      const testSet = new Set(testIdx);
      const train = comps.filter((_, i) => !testSet.has(i));
      const test = testIdx.map((i) => comps[i]!);
      const { med } = fitAndScore(train, test, asOf);
      foldMedians.push(med);
      perSeed.push(med);
    }
    seedMeans.push(median(perSeed));
  }
  const cvMean = foldMedians.reduce((a, b) => a + b, 0) / foldMedians.length;
  const seedStd = (() => {
    const m = seedMeans.reduce((a, b) => a + b, 0) / seedMeans.length;
    const ss = seedMeans.reduce((a, v) => a + (v - m) * (v - m), 0);
    return Math.sqrt(ss / (seedMeans.length - 1));
  })();
  const cvSe = seedStd / Math.sqrt(5);
  const cvLo = cvMean - 1.96 * cvSe;
  const cvHi = cvMean + 1.96 * cvSe;

  // ---- walk-forward: dated rows only, oldest 70% train, newest 30% test ----
  const dated = comps
    .map((p, i) => ({ p, i }))
    .filter(({ p }) => p.listed_at !== null)
    .sort((a, b) => (a.p.listed_at! < b.p.listed_at! ? -1 : a.p.listed_at! > b.p.listed_at! ? 1 : a.i - b.i));
  const nTrain = Math.floor(0.7 * dated.length);
  const wfTrain = dated.slice(0, nTrain).map((d) => d.p);
  const wfTest = dated.slice(nTrain).map((d) => d.p);
  const wf = fitAndScore(wfTrain, wfTest, asOf);
  const wfMed = wf.med;
  const [wfLo, wfHi] = bootstrapMedianCI(wf.absErrs, 500, 12345);

  // ---- 30 blind splits + the frozen seed-999 split ----
  const blindMeds: number[] = [];
  const blindWithin: number[] = [];
  const blindPct: number[] = [];
  const allAbsErrs: number[] = [];
  for (let seed = 0; seed < 30; seed++) {
    const { train, test } = stratifiedHoldout(comps.length, strata, 17, seed);
    const { med, absErrs, pctErrs } = fitAndScore(train.map((i) => comps[i]!), test.map((i) => comps[i]!), asOf);
    blindMeds.push(med);
    blindWithin.push(pctErrs.filter((e) => Math.abs(e) <= 0.3).length / pctErrs.length);
    blindPct.push(median(pctErrs));
    allAbsErrs.push(...absErrs);
  }
  const blindMean = blindMeds.reduce((a, b) => a + b, 0) / blindMeds.length;
  const blindStd = (() => {
    const m = blindMean;
    const ss = blindMeds.reduce((a, v) => a + (v - m) * (v - m), 0);
    return Math.sqrt(ss / (blindMeds.length - 1));
  })();
  const blindSe = blindStd / Math.sqrt(30);
  const blindLo = blindMean - 1.96 * blindSe;
  const blindHi = blindMean + 1.96 * blindSe;
  const within30 = blindWithin.reduce((a, b) => a + b, 0) / blindWithin.length;
  const medianPct = median(blindPct);

  const { train: tr999, test: te999 } = stratifiedHoldout(comps.length, strata, 17, 999);
  const b999 = fitAndScore(tr999.map((i) => comps[i]!), te999.map((i) => comps[i]!), asOf);
  const b999Within = b999.pctErrs.filter((e) => Math.abs(e) <= 0.3).length / b999.pctErrs.length;

  const sortedAbs = [...allAbsErrs].sort((a, b) => a - b);
  const errorP90 = quantileSorted(sortedAbs, 0.9);
  const errorFactor = Math.exp(errorP90);
  const errorMedian = median(sortedAbs);
  const errorFactorTypical = Math.exp(errorMedian);

  const round3 = (n: number): number => Math.round(n * 1000) / 1000;
  return {
    cv: {
      name: '5-fold cross-validation',
      kind: '5 folds x 5 seeds (25 fits), stratified by category',
      value: round3(cvMean),
      lo: round3(Math.max(0, cvLo)),
      hi: round3(cvHi),
      n: '128 comps',
      reading: `The model's typical error on a held-back protocol is ${round3(cvMean)} in log terms (about ${Math.round(Math.exp(cvMean))}x on value), 95% interval ${round3(Math.max(0, cvLo))} to ${round3(cvHi)}.`,
    },
    walk_forward: {
      name: 'Walk-forward',
      kind: 'oldest 70% train, newest 30% test (dated rows only)',
      value: round3(wfMed),
      lo: round3(Math.max(0, wfLo)),
      hi: round3(wfHi),
      n: `${wfTest.length} newest protocols`,
      reading: `Trained only on older launches and tested on the ${wfTest.length} newest, the error is ${round3(wfMed)} (95% bootstrap interval ${round3(Math.max(0, wfLo))} to ${round3(wfHi)}). This is the held-out test that matters for future launches.`,
    },
    blind30: {
      name: 'Blind holdout (x30)',
      kind: '17-protocol stratified holdout, 30 splits',
      value: round3(blindMean),
      lo: round3(Math.max(0, blindLo)),
      hi: round3(Math.max(0, blindHi)),
      n: '30 splits x 17 held out',
      reading: `Across 30 fresh holdouts the error is ${round3(blindMean)} (95% interval ${round3(Math.max(0, blindLo))} to ${round3(blindHi)}); ${Math.round(within30 * 100)}% of held-out launches land within 30% of the prediction.`,
    },
    error_p90_log: round3(errorP90),
    error_factor: Math.round(errorFactor * 10) / 10,
    /** The typical error (pooled median |log error| across the blind splits) and its factor: the board's plausible range. */
    error_median_log: round3(errorMedian),
    error_factor_typical: Math.round(errorFactorTypical * 10) / 10,
    within_30pct: Math.round(within30 * 100) / 100,
    blind_999: {
      med_abs_log: round3(b999.med),
      median_pct_err: round3(median(b999.pctErrs)),
      within_30pct: Math.round(b999Within * 100) / 100,
    },
  };
}
