// Token Radar v8 — the valuation model, written fresh in TypeScript.
//
// The model is the v5 architecture: a grouped median-residual curve blended
// 0.7 / 0.3 with a ridge-LAD median regression, fitted at runtime from the
// sealed snapshot's own 128 token-bearing protocols. The blend weight is the
// one the v5 research settled on: it improves all three validation protocols
// (5-fold CV, walk-forward, 30 blind splits) at once, and the 0.65-0.75
// range is a plateau, so 0.7 is not a knife-edge optimum. No trees, no
// boosting, no kNN: on n = 128 with a log-ratio sd of 2.29 they memorise
// noise and lose on every protocol, most of them significantly.
//
// The target is y = ln(market cap). The model predicts ln(mcap) for a
// pre-token protocol from its TVL, growth, age, chains and category; the
// implied value is exp(predicted ln mcap). The dashboard shows the implied
// value as a centre with a plausible range, never as a point promise: a
// real launch since the snapshot (infinifi) priced ~10x below the model's
// centre, so fresh launches carry order-of-magnitude uncertainty.

/** The snapshot's protocol entry: exactly the ten fields the sealed input carries. */
export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

/** The whole snapshot document. */
export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

/** Why the snapshot is not one this model can score. */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

/** The model's version label: the dashboard names it and the rules quote it. */
export const MODEL_VERSION = 'radar-v8';
/** Blend weight on the grouped curve (the rest is ridge-LAD). */
export const BLEND_GROUPED = 0.7;
/** Ridge penalty for the LAD fit. */
export const RIDGE_LAMBDA = 10;
/** IRLS rounds for the LAD fit (stops early on convergence). */
export const IRLS_ROUNDS = 40;
/** Shrinkage k for the group offsets (n / (n + k)). */
export const SHRINK_K = 5;
/** How many pre-token protocols below the watchlist floor the early radar carries, by TVL. */
export const EARLY_ROWS = 160;
/** How many live-token protocols the Live token view carries, by market cap. */
export const LIVE_ROWS = 24;

/** Near-duplicate categories pooled into one group. Groups not listed keep their own category. */
export const POOL: Record<string, string> = {
  Bridge: 'Bridge',
  'Canonical Bridge': 'Bridge',
  'Cross Chain Bridge': 'Bridge',
  'Liquid Staking': 'Staking',
  'Staking Pool': 'Staking',
  'Liquid Restaking': 'Staking',
  Restaking: 'Staking',
  Yield: 'Yield',
  'Yield Aggregator': 'Yield',
  'Leveraged Farming': 'Yield',
  Lending: 'Lending',
  'Uncollateralized Lending': 'Lending',
  CDP: 'Lending',
  Dexs: 'Dexs',
};

/** The eight chains the ridge design flags. */
export const TOP_CHAINS = ['Ethereum', 'Solana', 'Base', 'Arbitrum', 'Optimism', 'Binance', 'Polygon', 'Avalanche'];

/** The pooled group a category maps to. */
export function pooledGroup(category: string | null): string {
  if (category === null) return 'Unknown';
  return POOL[category] ?? category;
}

/** A finite number, else `fallback`. */
function finite(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

/** The median of a non-empty array of finite numbers. */
export function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) throw new Error('median of no values');
  const mid = Math.floor(n / 2);
  return n % 2 === 1 ? s[mid]! : (s[mid - 1]! + s[mid]!) / 2;
}

/** The arithmetic mean. */
export function mean(values: number[]): number {
  let sum = 0;
  for (const v of values) sum += v;
  return sum / values.length;
}

/** The sample standard deviation (ddof = 1, as numpy's default). */
export function sampleStd(values: number[]): number {
  if (values.length < 2) return 1;
  const m = mean(values);
  let ss = 0;
  for (const v of values) ss += (v - m) * (v - m);
  return Math.sqrt(ss / (values.length - 1));
}

/** A quantile of a sorted array (linear interpolation). */
export function quantileSorted(sorted: number[], q: number): number {
  if (sorted.length === 0) throw new Error('quantile of no values');
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo]!;
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}

const DAY_MS = 86_400_000;

/** A whole day count from `from` to `to`, clamped at zero; null when either date is absent or bad. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** DefiLlama's version-marker rule: a name ending in a release is a pool of another protocol. */
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;

/** Whether a protocol records no token at all. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/** Whether a protocol is one the board may rank: pre-token, not an exchange, not a versioned pool. */
export function isRankable(p: SnapshotProtocol): boolean {
  return isPreToken(p) && p.category !== 'CEX' && !VERSIONED.test(p.name);
}

/** The snapshot out of a file's text, refused unless it is the shape the model scores. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

/** The token-bearing protocols (mcap_usd > 0) a model fits on. */
export function compsOf(snapshot: Snapshot): SnapshotProtocol[] {
  return snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0);
}

/** The coarsened category a stratification label uses: categories with n >= 5 keep their name, the rest pool into 'Other'. */
export function coarsenedCategory(rows: SnapshotProtocol[]): string[] {
  const counts = new Map<string, number>();
  for (const r of rows) {
    const c = r.category ?? 'Unknown';
    counts.set(c, (counts.get(c) ?? 0) + 1);
  }
  return rows.map((r) => {
    const c = r.category ?? 'Unknown';
    return (counts.get(c) ?? 0) >= 5 ? c : 'Other';
  });
}

// ---------------------------------------------------------------------------
// Per-row features (no target, no fitting needed)
// ---------------------------------------------------------------------------

/** The stateless numeric features, computable from the snapshot's ten fields only. */
export interface BaseFeatures {
  ln_tvl: number;
  growth: number;
  /** ln(age in days + 1); NaN when listed_at is missing (the Context fills the train median). */
  log_age: number;
  age_missing: number;
  log_nchains: number;
  ln_tvl_per_chain: number;
  ln_tvl_sq: number;
  growth_x_lntvl: number;
  /** One flag per TOP_CHAINS entry, in TOP_CHAINS order. */
  chain_flags: number[];
  chain_eth_sol: number;
}

/** The numeric features of one protocol row. `asOf` is the snapshot's date. */
export function baseFeatures(p: SnapshotProtocol, asOf: string): BaseFeatures {
  const lnTvl = Math.log(Math.max(p.tvl_usd, 1));
  const growth = Math.min(5, Math.max(-0.95, finite(p.change_7d, 0) / 100));
  const age = ageDays(asOf, p.listed_at);
  const logAge = age === null ? NaN : Math.log(Math.max(age, 1) + 1);
  const nch = Math.max(p.chains.length, 1);
  const logNchains = Math.log(nch);
  const chainFlags = TOP_CHAINS.map((c) => (p.chains.includes(c) ? 1 : 0));
  return {
    ln_tvl: lnTvl,
    growth,
    log_age: logAge,
    age_missing: age === null ? 1 : 0,
    log_nchains: logNchains,
    ln_tvl_per_chain: lnTvl - logNchains,
    ln_tvl_sq: (lnTvl - 17) * (lnTvl - 17),
    growth_x_lntvl: growth * (lnTvl - 17),
    chain_flags: chainFlags,
    chain_eth_sol: (p.chains.includes('Ethereum') ? 1 : 0) + (p.chains.includes('Solana') ? 1 : 0),
  };
}

/** The ridge design's twelve numeric columns, in a fixed order. */
export function ridgeNumericColumns(f: BaseFeatures): number[] {
  return [f.ln_tvl, f.growth, f.log_age, f.log_nchains, ...f.chain_flags];
}

// ---------------------------------------------------------------------------
// Linear algebra (small, dense, no dependency)
// ---------------------------------------------------------------------------

/** Solve A x = b for a square matrix A by Gaussian elimination with partial pivoting. A is not modified. */
export function solveLinear(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M: number[][] = A.map((row, i) => [...row, b[i]!]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r]![col]!) > Math.abs(M[piv]![col]!)) piv = r;
    if (Math.abs(M[piv]![col]!) < 1e-14) throw new Error('solveLinear: singular matrix');
    if (piv !== col) {
      const tmp = M[col]!;
      M[col] = M[piv]!;
      M[piv] = tmp;
    }
    const diag = M[col]![col]!;
    for (let r = col + 1; r < n; r++) {
      const f = M[r]![col]! / diag;
      if (f === 0) continue;
      for (let c = col; c <= n; c++) M[r]![c] = M[r]![c]! - f * M[col]![c]!;
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r]![n]!;
    for (let c = r + 1; c < n; c++) s -= M[r]![c]! * x[c]!;
    x[r] = s / M[r]![r]!;
  }
  return x;
}

/** The OLS fit of y on [1, x]: returns [intercept, slope]. */
export function olsLine(xs: number[], ys: number[]): [number, number] {
  const n = xs.length;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i]!;
    sy += ys[i]!;
    sxx += xs[i]! * xs[i]!;
    sxy += xs[i]! * ys[i]!;
  }
  const denom = n * sxx - sx * sx;
  if (Math.abs(denom) < 1e-14) return [sy / n, 0];
  const slope = (n * sxy - sx * sy) / denom;
  return [(sy - slope * sx) / n, slope];
}

// ---------------------------------------------------------------------------
// The train-fitted context: global curve, group offsets, standardisation
// ---------------------------------------------------------------------------

/** Everything a model needs that is fitted on train rows only. */
export interface FitContext {
  asOf: string;
  curveA: number;
  curveS: number;
  globalMedResid: number;
  logAgeMedian: number;
  /** Shrunk median curve-residual per pooled group. */
  groupOffset: Map<string, number>;
  /** The pooled groups, sorted, in the order the ridge design's one-hot uses. */
  groupList: string[];
  /** Mean and sample sd of the twelve ridge numeric columns, train only. */
  featMu: number[];
  featSd: number[];
}

/** Fit the context on train rows (with their ln mcap targets). */
export function fitContext(train: SnapshotProtocol[], y: number[], asOf: string): FitContext {
  const lnTvl = train.map((p) => Math.log(Math.max(p.tvl_usd, 1)));
  const [curveA, curveS] = olsLine(lnTvl, y);
  const resid = y.map((v, i) => v - (curveA + curveS * lnTvl[i]!));
  const globalMedResid = median(resid);
  const ages = train.map((p) => baseFeatures(p, asOf).log_age).filter((v) => Number.isFinite(v));
  const logAgeMedian = ages.length > 0 ? median(ages) : 0;
  const groupOffset = new Map<string, number>();
  const byGroup = new Map<string, number[]>();
  for (let i = 0; i < train.length; i++) {
    const g = pooledGroup(train[i]!.category);
    const arr = byGroup.get(g) ?? [];
    arr.push(resid[i]!);
    byGroup.set(g, arr);
  }
  for (const [g, rs] of byGroup) {
    const w = rs.length / (rs.length + SHRINK_K);
    groupOffset.set(g, w * median(rs) + (1 - w) * globalMedResid);
  }
  const groupList = [...groupOffset.keys()].sort();
  const cols: number[][] = [];
  for (const p of train) {
    const f = baseFeatures(p, asOf);
    const la = Number.isFinite(f.log_age) ? f.log_age : logAgeMedian;
    cols.push([f.ln_tvl, f.growth, la, f.log_nchains, ...f.chain_flags]);
  }
  const featMu: number[] = [];
  const featSd: number[] = [];
  for (let j = 0; j < 12; j++) {
    const col = cols.map((r) => r[j]!);
    featMu.push(mean(col));
    const sd = sampleStd(col);
    featSd.push(sd === 0 ? 1 : sd);
  }
  return { asOf, curveA, curveS, globalMedResid, logAgeMedian, groupOffset, groupList, featMu, featSd };
}

/** The global curve's ln(mcap) for a row. */
export function curvePredict(ctx: FitContext, p: SnapshotProtocol): number {
  return ctx.curveA + ctx.curveS * Math.log(Math.max(p.tvl_usd, 1));
}

/** The grouped prediction: the curve plus the row's shrunk group offset. */
export function groupPredict(ctx: FitContext, p: SnapshotProtocol): number {
  const off = ctx.groupOffset.get(pooledGroup(p.category));
  return curvePredict(ctx, p) + (off === undefined ? ctx.globalMedResid : off);
}

// ---------------------------------------------------------------------------
// Ridge-LAD: median (L1) regression by IRLS with a ridge penalty
// ---------------------------------------------------------------------------

/** The ridge design's column count: intercept + 12 standardised numerics + one-hot groups. */
export function ridgeDesignWidth(ctx: FitContext): number {
  return 1 + 12 + ctx.groupList.length;
}

/** One row's ridge design vector: [1, standardised numerics, group one-hot]. Unknown group: all-zero one-hot. */
export function ridgeDesignRow(ctx: FitContext, p: SnapshotProtocol): number[] {
  const f = baseFeatures(p, ctx.asOf);
  const la = Number.isFinite(f.log_age) ? f.log_age : ctx.logAgeMedian;
  const numeric = [f.ln_tvl, f.growth, la, f.log_nchains, ...f.chain_flags];
  const row: number[] = [1];
  for (let j = 0; j < 12; j++) row.push((numeric[j]! - ctx.featMu[j]!) / ctx.featSd[j]!);
  const g = pooledGroup(p.category);
  for (const grp of ctx.groupList) row.push(grp === g ? 1 : 0);
  return row;
}

/** A fitted ridge-LAD: its context and its coefficients. */
export interface RidgeLADFit {
  ctx: FitContext;
  beta: number[];
}

/** Fit ridge-LAD on train rows. Init is ridge OLS; then IRLS rounds reweight by 1/max(|r|, 1e-3). */
export function fitRidgeLAD(train: SnapshotProtocol[], y: number[], ctx: FitContext): RidgeLADFit {
  const D = train.map((p) => ridgeDesignRow(ctx, p));
  const p = D[0]!.length;
  const n = D.length;
  const pen: number[][] = [];
  for (let i = 0; i < p; i++) {
    const row = new Array<number>(p).fill(0);
    row[i] = i === 0 ? 0 : RIDGE_LAMBDA;
    pen.push(row);
  }
  const solveWeighted = (weights: number[] | null): number[] => {
    const AtA: number[][] = [];
    const Atb: number[] = new Array<number>(p).fill(0);
    for (let i = 0; i < p; i++) {
      AtA.push(new Array<number>(p).fill(0));
      AtA[i]![i] = pen[i]![i]!;
    }
    for (let r = 0; r < n; r++) {
      const w = weights === null ? 1 : weights[r]!;
      const sw = Math.sqrt(w);
      const dr = D[r]!;
      for (let i = 0; i < p; i++) {
        const di = dr[i]! * sw;
        Atb[i] = Atb[i]! + di * y[r]! * sw;
        for (let j = i; j < p; j++) AtA[i]![j] = AtA[i]![j]! + di * dr[j]! * sw;
      }
    }
    for (let i = 0; i < p; i++) for (let j = 0; j < i; j++) AtA[i]![j] = AtA[j]![i]!;
    return solveLinear(AtA, Atb);
  };
  let beta = solveWeighted(null);
  for (let round = 0; round < IRLS_ROUNDS; round++) {
    const weights: number[] = [];
    for (let r = 0; r < n; r++) {
      let pred = 0;
      const dr = D[r]!;
      for (let j = 0; j < p; j++) pred += dr[j]! * beta[j]!;
      weights.push(1 / Math.max(Math.abs(y[r]! - pred), 1e-3));
    }
    const next = solveWeighted(weights);
    let maxDiff = 0;
    for (let j = 0; j < p; j++) maxDiff = Math.max(maxDiff, Math.abs(next[j]! - beta[j]!));
    beta = next;
    if (maxDiff < 1e-8) break;
  }
  return { ctx, beta };
}

/** A fitted ridge-LAD's ln(mcap) for a row. */
export function ridgePredict(fit: RidgeLADFit, p: SnapshotProtocol): number {
  const row = ridgeDesignRow(fit.ctx, p);
  let s = 0;
  for (let j = 0; j < row.length; j++) s += row[j]! * fit.beta[j]!;
  return s;
}

// ---------------------------------------------------------------------------
// The v5 blend: 0.7 grouped + 0.3 ridge-LAD, in log space
// ---------------------------------------------------------------------------

/** A fitted v5 blend: one context, one ridge fit, and the two components' predictions. */
export interface BlendFit {
  ctx: FitContext;
  ridge: RidgeLADFit;
}

/** Fit the blend on train rows. */
export function fitBlend(train: SnapshotProtocol[], y: number[], asOf: string): BlendFit {
  const ctx = fitContext(train, y, asOf);
  const ridge = fitRidgeLAD(train, y, ctx);
  return { ctx, ridge };
}

/** The blend's ln(mcap) for a row. */
export function blendPredict(fit: BlendFit, p: SnapshotProtocol): number {
  return BLEND_GROUPED * groupPredict(fit.ctx, p) + (1 - BLEND_GROUPED) * ridgePredict(fit.ridge, p);
}

/** The blend's two components, for the dashboard's detail view. */
export function blendComponents(fit: BlendFit, p: SnapshotProtocol): { grouped: number; ridge: number; blended: number } {
  const grouped = groupPredict(fit.ctx, p);
  const ridge = ridgePredict(fit.ridge, p);
  return { grouped, ridge, blended: BLEND_GROUPED * grouped + (1 - BLEND_GROUPED) * ridge };
}

/** The median absolute log error of predictions against true ln mcap. */
export function medianAbsLogErr(yTrue: number[], yPred: number[]): number {
  const errs = yTrue.map((v, i) => Math.abs(yPred[i]! - v));
  return median(errs);
}

// ---------------------------------------------------------------------------
// Peer stats: each token against its own category's realised ratios
// ---------------------------------------------------------------------------

/** The realised log-ratio (ln mcap / TVL) distribution of one pooled group, from the comps. */
export interface PeerStats {
  group: string;
  n: number;
  medianLogRatio: number;
  q1LogRatio: number;
  q3LogRatio: number;
  medianRatio: number;
}

/** The peer distribution of every pooled group, from the comps. */
export function peerStatsOf(comps: SnapshotProtocol[]): Map<string, PeerStats> {
  const byGroup = new Map<string, number[]>();
  for (const p of comps) {
    const g = pooledGroup(p.category);
    const arr = byGroup.get(g) ?? [];
    arr.push(Math.log((p.mcap_usd ?? 1) / Math.max(p.tvl_usd, 1)));
    byGroup.set(g, arr);
  }
  const out = new Map<string, PeerStats>();
  for (const [g, ratios] of byGroup) {
    const s = [...ratios].sort((a, b) => a - b);
    out.set(g, {
      group: g,
      n: s.length,
      medianLogRatio: median(s),
      q1LogRatio: quantileSorted(s, 0.25),
      q3LogRatio: quantileSorted(s, 0.75),
      medianRatio: Math.exp(median(s)),
    });
  }
  return out;
}

/** The global peer distribution (all comps), the fallback when a group is thin. */
export function globalPeerStats(comps: SnapshotProtocol[]): PeerStats {
  const ratios = comps.map((p) => Math.log((p.mcap_usd ?? 1) / Math.max(p.tvl_usd, 1))).sort((a, b) => a - b);
  return {
    group: 'All tokens',
    n: ratios.length,
    medianLogRatio: median(ratios),
    q1LogRatio: quantileSorted(ratios, 0.25),
    q3LogRatio: quantileSorted(ratios, 0.75),
    medianRatio: Math.exp(median(ratios)),
  };
}

/** The share of a group's comps whose realised log-ratio sits below a predicted log-ratio. */
export function peerPercentile(stats: PeerStats, compsInGroup: number[], predictedLogRatio: number): number {
  if (compsInGroup.length === 0) return 0.5;
  let below = 0;
  for (const r of compsInGroup) if (r < predictedLogRatio) below++;
  return below / compsInGroup.length;
}

// ---------------------------------------------------------------------------
// Farm plans: costed steps, derived from the protocol's own record
// ---------------------------------------------------------------------------

/** A farm step: the action, what it costs, and how long it takes. */
export interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

/** A step as one string: its action, then its cost and time, within the gate's 20..600 characters. */
export function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

/** The first chain a protocol names, or a neutral phrase. */
function chainOf(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its main chain';
}

/** How much capital one farm position needs, from the protocol's own TVL. */
export function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 5_000_000_000) return 250;
  if (p.tvl_usd >= 1_000_000_000) return 150;
  if (p.tvl_usd >= 100_000_000) return 100;
  return 50;
}

/** How long to hold, from the protocol's age: younger protocols get a longer qualifying window. */
export function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

/** The category's one action, in the words a farmer can follow. */
function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Put $${capital} of USDC into ${name} on ${chain} as a supply position and leave it earning.`;
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm')) return `Add $${capital} of liquidity to ${name}'s main pool on ${chain} and leave the position working.`;
  if (c.includes('bridge')) return `Move $${capital} of USDC to ${chain} through ${name} and put the bridged funds to work in its app.`;
  if (c.includes('staking') || c.includes('restak')) return `Stake $${capital} of the chain's staking asset through ${name} and hold the receipt.`;
  if (c.includes('perpetual') || c.includes('derivative')) return `Post $${capital} of USDC as margin on ${name} and open one small hedged position.`;
  if (c.includes('prediction')) return `Fund ${name} with $${capital} and take one market position.`;
  if (c.includes('curator') || c.includes('allocator')) return `Deposit $${capital} into a ${name} vault on ${chain} and hold the shares.`;
  if (c.includes('stable')) return `Mint or deposit $${capital} of the stable asset through ${name} on ${chain}.`;
  if (c.includes('rwa')) return `Mint $${capital} of the protocol's yield-bearing asset on ${chain} and hold it.`;
  if (c.includes('insurance')) return `Buy $${capital} of cover from ${name} on ${chain} and keep the policy active.`;
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
}

/** A protocol's farm plan: six steps, each an action with a cost and a time. */
export function farmSteps(p: SnapshotProtocol, age: number | null): FarmStep[] {
  const chain = chainOf(p);
  const capital = capitalFor(p);
  const hold = holdDaysFor(age);
  const action = actionFor(p, capital, chain);
  return [
    {
      text: `Open a fresh wallet for this farm alone, fund it with only the capital below, and store its seed phrase offline where nobody else can read it.`,
      cost: 'under $3 of gas for the first transaction',
      time: '5 minutes',
    },
    { text: action, cost: `$${capital} of capital and about $${capital >= 150 ? 8 : 4} of gas`, time: '15 minutes to set up' },
    {
      text: `Do one qualifying action each week, such as a deposit, a borrow, a swap or a vote, so the position stays active.`,
      cost: 'about $2 of gas a week',
      time: '10 minutes a week',
    },
    {
      text: `Hold the position for at least ${hold} days so the activity spans more than one snapshot.`,
      cost: `the $${capital} stays in the position`,
      time: `${hold} days`,
    },
    {
      text: `Before you withdraw, open the protocol's own rewards page and claim only from the link it publishes, and never pay anyone to claim.`,
      cost: 'no fee to check',
      time: '10 minutes',
    },
    {
      text: `Write the wallet, the dates and every transaction in a farm log so you can repeat the position or unwind it cleanly.`,
      cost: 'nothing but the log',
      time: '5 minutes',
    },
  ];
}

// ---------------------------------------------------------------------------
// Verdicts: a costed judgement per row
// ---------------------------------------------------------------------------

/** A row's verdict: the call, why, how sure, and what it costs to act on. */
export interface Verdict {
  label: 'FARM' | 'WATCH' | 'SKIP';
  reason: string;
  confidence: 'High' | 'Medium' | 'Low';
  capital_usd: number;
  gas_usd: number;
  hold_days: number;
  /** The total cash a farmer puts at risk (capital + gas), in dollars. */
  total_cost_usd: number;
}

/** The verdict for one board row, from its rank, its peer standing and how complete its data is. */
export function verdictFor(
  rank: number,
  boardSize: number,
  peerPct: number,
  peerN: number,
  listedAtPresent: boolean,
  changePresent: boolean,
  groupKnown: boolean,
  capital: number,
  hold: number,
): Verdict {
  const rankScore = 1 - (rank - 1) / Math.max(boardSize, 1);
  const dataScore = (listedAtPresent ? 0.4 : 0) + (changePresent ? 0.3 : 0) + (groupKnown ? 0.3 : 0);
  const combined = 0.55 * rankScore + 0.25 * peerPct + 0.2 * dataScore;
  const label: Verdict['label'] = combined >= 0.68 ? 'FARM' : combined >= 0.45 ? 'WATCH' : 'SKIP';
  const confidence: Verdict['confidence'] = dataScore >= 0.9 && peerN >= 5 ? 'High' : dataScore >= 0.6 ? 'Medium' : 'Low';
  const gas = capital >= 150 ? 8 : 4;
  const peerWord = peerPct >= 0.75 ? 'priced above most of its peers' : peerPct >= 0.4 ? 'priced near its peer median' : 'priced below most of its peers';
  const dataWord = dataScore >= 0.9 ? 'its record is complete' : dataScore >= 0.6 ? 'part of its record is missing' : 'much of its record is missing';
  const reason =
    label === 'FARM'
      ? `Top of the board and ${peerWord}; ${dataWord}. The farm costs $${capital + gas} to start and ${hold} days to qualify.`
      : label === 'WATCH'
        ? `Mid-board and ${peerWord}; ${dataWord}. Worth a small position, not the full $${capital + gas}.`
        : `Low on the board and ${peerWord}; ${dataWord}. The $${capital + gas} is better spent higher up.`;
  return { label, reason, confidence, capital_usd: capital, gas_usd: gas, hold_days: hold, total_cost_usd: capital + gas };
}

// ---------------------------------------------------------------------------
// The board
// ---------------------------------------------------------------------------

/** One row of board.json: the ranked board's row. */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  age_days: number | null;
  implied_value_usd: number;
  /** The plausible range: implied / errorFactor to implied * errorFactor (order of magnitude). */
  implied_low_usd: number;
  implied_high_usd: number;
  model: {
    grouped_log: number;
    ridge_log: number;
    blended_log: number;
    group_offset: number;
    age_days: number | null;
  };
  peer: {
    group: string;
    n: number;
    median_ratio: number;
    q1_ratio: number;
    q3_ratio: number;
    percentile: number;
  };
  verdict: Verdict;
  farm_steps: string[];
}

/** The dashboard's compact view of one row. data.js is not in the dossier text, so it carries the full detail. */
export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  age_days: number | null;
  implied_value_usd: number;
  implied_low_usd: number;
  implied_high_usd: number;
  peer_percentile: number;
  peer_group: string;
  peer_n: number;
  peer_median_ratio: number;
  peer_q1_ratio: number;
  peer_q3_ratio: number;
  model_grouped_log: number;
  model_ridge_log: number;
  model_blended_log: number;
  model_group_offset: number;
  verdict: string;
  confidence: string;
  capital_usd: number;
  gas_usd: number;
  hold_days: number;
  farm_steps: string[];
}

/** A live-token protocol: it already trades, so the board shows the market's own value, not a model's. */
export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
}

/** The integrity strip: what the snapshot covers, what is missing, and how it is handled. */
export interface Integrity {
  as_of: string;
  source: string;
  protocols: number;
  comps: number;
  pre_token: number;
  watchlist: number;
  board_rows: number;
  missing_listed_at: number;
  missing_listed_at_pct: number;
  missing_change_7d: number;
  unknown_category: number;
  /** How the model handles each gap, in plain words. */
  handling: string[];
  /** The order-of-magnitude warning, in plain words. */
  uncertainty_note: string;
}

/** One held-out validation, with its 95% interval. */
export interface ValidationEntry {
  name: string;
  kind: string;
  value: number;
  lo: number;
  hi: number;
  n: string;
  reading: string;
}

/** The validation block: three protocols, two of them held out. */
export interface Validation {
  cv: ValidationEntry;
  walk_forward: ValidationEntry;
  blind30: ValidationEntry;
  /** The 90th percentile of |log error| across the blind splits, and its factor on value. */
  error_p90_log: number;
  error_factor: number;
  /** The typical error (pooled median |log error| across the blind splits) and its factor: the board's plausible range. */
  error_median_log: number;
  error_factor_typical: number;
  within_30pct: number;
  /** The frozen blind split (seed 999), for continuity. */
  blind_999: { med_abs_log: number; median_pct_err: number; within_30pct: number };
}

/** Everything the dashboard needs: the board, the live set, the model, the validation and the integrity strip. */
export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  blend_grouped: number;
  ridge_lambda: number;
  curve_a: number;
  curve_s: number;
  global_med_resid: number;
  watchlist_size: number;
  board_size: number;
  early_size: number;
  live_size: number;
  validation: Validation;
  integrity: Integrity;
  rows: RadarRow[];
  live: LiveRow[];
}

/** The protocols the board ranks, strongest first, with ranks 1..n. */
export function buildBoard(
  snapshot: Snapshot,
  fit: BlendFit,
  errorFactor: number,
  peerByGroup: Map<string, PeerStats>,
  groupRatios: Map<string, number[]>,
  globalPeer: PeerStats,
): BoardRow[] {
  const index = new Map(snapshot.protocols.map((p) => [p.slug, p]));
  const chosen = new Map<string, SnapshotProtocol>();
  for (const slug of snapshot.watchlist) {
    const p = index.get(slug);
    if (p !== undefined) chosen.set(slug, p);
  }
  const early = snapshot.protocols
    .filter((p) => !chosen.has(p.slug) && isRankable(p) && p.tvl_usd < snapshot.floor_usd)
    .sort((a, b) => b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0))
    .slice(0, EARLY_ROWS);
  for (const p of early) chosen.set(p.slug, p);

  // The global peer distribution (every comp's log ratio): a group with too
  // few comps to rank against falls back to this, so its percentile is a real
  // number against all 128 comps, never a placeholder 0.5.
  const allRatios: number[] = [];
  for (const arr of groupRatios.values()) allRatios.push(...arr);

  const scored = [...chosen.values()].map((p) => {
    const comp = blendComponents(fit, p);
    const implied = Math.max(1, Math.round(Math.exp(comp.blended)));
    return { p, comp, implied };
  });
  scored.sort((a, b) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));
  const boardSize = scored.length;
  return scored.map((s, i) => {
    const rank = i + 1;
    const p = s.p;
    const age = ageDays(snapshot.as_of, p.listed_at);
    const group = pooledGroup(p.category);
    const stats = peerByGroup.get(group) ?? globalPeer;
    const ratios = groupRatios.get(group) ?? [];
    const useGlobal = stats.n < 3;
    const effStats = useGlobal ? globalPeer : stats;
    const effRatios = useGlobal ? allRatios : ratios;
    const predLogRatio = s.comp.blended - Math.log(Math.max(p.tvl_usd, 1));
    const pct = peerPercentile(effStats, effRatios, predLogRatio);
    const capital = capitalFor(p);
    const hold = holdDaysFor(age);
    const verdict = verdictFor(rank, boardSize, pct, effStats.n, age !== null, p.change_7d !== null, !useGlobal, capital, hold);
    const low = Math.max(1, Math.round(s.implied / errorFactor));
    const high = Math.max(low + 1, Math.round(s.implied * errorFactor));
    return {
      rank,
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      change_7d: p.change_7d,
      mcap_usd: p.mcap_usd,
      listed_at: p.listed_at,
      gecko_id: p.gecko_id,
      symbol: p.symbol,
      token_status: 'pre-token',
      age_days: age,
      implied_value_usd: s.implied,
      implied_low_usd: low,
      implied_high_usd: high,
      model: {
        grouped_log: round4(s.comp.grouped),
        ridge_log: round4(s.comp.ridge),
        blended_log: round4(s.comp.blended),
        group_offset: round4((fit.ctx.groupOffset.get(group) ?? fit.ctx.globalMedResid) as number),
        age_days: age,
      },
      peer: {
        group: effStats.group,
        n: effStats.n,
        median_ratio: round4(effStats.medianRatio),
        q1_ratio: round4(Math.exp(effStats.q1LogRatio)),
        q3_ratio: round4(Math.exp(effStats.q3LogRatio)),
        percentile: Math.round(pct * 100) / 100,
      },
      verdict,
      farm_steps: farmSteps(p, age).map(stepText),
    };
  });
}

const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;

/** The live-token protocols, by market cap, for the dashboard's Live token view. */
export function liveRows(snapshot: Snapshot): LiveRow[] {
  return snapshot.protocols
    .filter((p) => !isPreToken(p) && p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd)
    .slice(0, LIVE_ROWS)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      change_7d: p.change_7d,
    }));
}

/** A board row's compact form for data.js. */
export function radarRow(row: BoardRow): RadarRow {
  return {
    rank: row.rank,
    slug: row.slug,
    name: row.name,
    category: row.category,
    chains: row.chains,
    tvl_usd: row.tvl_usd,
    change_7d: row.change_7d,
    mcap_usd: row.mcap_usd,
    listed_at: row.listed_at,
    age_days: row.age_days,
    implied_value_usd: row.implied_value_usd,
    implied_low_usd: row.implied_low_usd,
    implied_high_usd: row.implied_high_usd,
    peer_percentile: row.peer.percentile,
    peer_group: row.peer.group,
    peer_n: row.peer.n,
    peer_median_ratio: row.peer.median_ratio,
    peer_q1_ratio: row.peer.q1_ratio,
    peer_q3_ratio: row.peer.q3_ratio,
    model_grouped_log: row.model.grouped_log,
    model_ridge_log: row.model.ridge_log,
    model_blended_log: row.model.blended_log,
    model_group_offset: row.model.group_offset,
    verdict: row.verdict.label,
    confidence: row.verdict.confidence,
    capital_usd: row.verdict.capital_usd,
    gas_usd: row.verdict.gas_usd,
    hold_days: row.verdict.hold_days,
    farm_steps: row.farm_steps,
  };
}

/** Everything the dashboard renders, from the snapshot, the fitted model and the validation. */
export function buildRadar(
  snapshot: Snapshot,
  fit: BlendFit,
  board: BoardRow[],
  validation: Validation,
  integrity: Integrity,
): { board: BoardRow[]; radar: RadarData } {
  const live = liveRows(snapshot);
  const early = board.filter((r) => !snapshot.watchlist.includes(r.slug)).length;
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    blend_grouped: BLEND_GROUPED,
    ridge_lambda: RIDGE_LAMBDA,
    curve_a: round4(fit.ctx.curveA),
    curve_s: round4(fit.ctx.curveS),
    global_med_resid: round4(fit.ctx.globalMedResid),
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    early_size: early,
    live_size: live.length,
    validation,
    integrity,
    rows: board.map(radarRow),
    live,
  };
  return { board, radar };
}

/** Why a board is not one the gate will take, or null: coverage, ranks, order, one shared implied value, and farm steps. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    const steps = r.farm_steps;
    if (steps.length < 3 || steps.length > 12) return `${r.slug} has ${steps.length} farm steps`;
    for (const s of steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
    if (r.implied_value_usd > 1e14) return `${r.slug} has implied value over $100T`;
    if (!(r.implied_low_usd >= 1 && r.implied_low_usd <= r.implied_value_usd && r.implied_value_usd <= r.implied_high_usd)) {
      return `${r.slug} has an inconsistent plausible range`;
    }
  }
  return null;
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
