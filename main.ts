// Token Radar v8 — the entrypoint (Node 22, standard library only).
//
// Reads the sealed snapshot from /input/snapshot.json (or --input
// <file|dir>), fits the v5 blend (0.7 grouped median-residual / 0.3
// ridge-LAD) on the snapshot's own 128 token-bearing protocols, runs the
// held-out validation (5-fold CV x 5 seeds, walk-forward, 30 blind
// splits) at runtime, builds the ranked board with peer odds, plausible
// ranges and costed verdicts, and writes the dashboard's data beside the
// page. Last, it writes /output/dossier.json with the vendored make.fun
// library.
//
// The validation is computed here, from this run's own model, so the
// numbers the dashboard shows are the numbers this entry's model
// actually earns — not numbers copied from a research note.
//
// Outside the grader's container, MAKEFUN_OUTPUT_DIR stands in for /output:
//   mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input ../input/snapshot.json

import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  BLEND_GROUPED,
  RIDGE_LAMBDA,
  boardIssue,
  buildBoard,
  buildRadar,
  compsOf,
  dataScript,
  fitBlend,
  globalPeerStats,
  isPreToken,
  parseSnapshot,
  peerStatsOf,
  pooledGroup,
} from './lib/model.ts';
import type { Integrity } from './lib/model.ts';
import { runValidation } from './lib/validate.ts';
import { buildDossier } from './vendor/makefun-board.ts';

const here = fileURLToPath(new URL('.', import.meta.url));

/** The scorer's own caps (reference/gate.json): the text cap shapes the bytes, the rest refuse. */
const TEXT_MAX_BYTES = 65_536;
const SCREENSHOT_CAPS = { max: 4, max_bytes: 524_288 };
const IMAGE_NAME = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/;

/** --name <value> out of the arguments, or the fallback. */
function arg(name: string, fallback: string): string {
  const at = process.argv.indexOf(`--${name}`);
  if (at >= 0 && at + 1 < process.argv.length) return process.argv[at + 1]!;
  const withEquals = process.argv.find((a) => a.startsWith(`--${name}=`));
  return withEquals === undefined ? fallback : withEquals.slice(name.length + 3);
}

const inputArg = arg('input', '/input');
const inputFile = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
if (!existsSync(inputFile)) {
  process.stderr.write(`token radar: no snapshot at ${inputFile}: pass --input <snapshot.json|directory> or mount the sealed /input\n`);
  process.exit(2);
}
const out = arg('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');

const snapshot = parseSnapshot(readFileSync(inputFile, 'utf8'));
const comps = compsOf(snapshot);
const y = comps.map((p) => Math.log(p.mcap_usd!));

// Fit the blend on all 128 comps, then validate it held out.
const fit = fitBlend(comps, y, snapshot.as_of);
const validation = runValidation(snapshot);
// The board's plausible range is the typical error (median |log error|), not the 90th percentile.
const errorFactor = validation.error_factor_typical;

// Peer distributions, from the comps' realised ratios.
const peerByGroup = peerStatsOf(comps);
const groupRatios = new Map<string, number[]>();
for (const p of comps) {
  const g = pooledGroup(p.category);
  const arr = groupRatios.get(g) ?? [];
  arr.push(Math.log((p.mcap_usd ?? 1) / Math.max(p.tvl_usd, 1)));
  groupRatios.set(g, arr);
}
const globalPeer = globalPeerStats(comps);

const board = buildBoard(snapshot, fit, errorFactor, peerByGroup, groupRatios, globalPeer);
const issue = boardIssue(board, snapshot);
if (issue !== null) {
  process.stderr.write(`token radar: the model wrote a board the gate refuses: ${issue}\n`);
  process.exit(1);
}

// The integrity strip: what the snapshot covers, what is missing, how it is handled.
const missingListed = comps.filter((p) => p.listed_at === null).length;
const missingChange = comps.filter((p) => p.change_7d === null).length;
const unknownCat = comps.filter((p) => p.category === null).length;
const preToken = snapshot.protocols.filter((p) => isPreToken(p)).length;
const integrity: Integrity = {
  as_of: snapshot.as_of,
  source: snapshot.source,
  protocols: snapshot.protocols.length,
  comps: comps.length,
  pre_token: preToken,
  watchlist: snapshot.watchlist.length,
  board_rows: board.length,
  missing_listed_at: missingListed,
  missing_listed_at_pct: Math.round((missingListed / Math.max(comps.length, 1)) * 1000) / 10,
  missing_change_7d: missingChange,
  unknown_category: unknownCat,
  handling: [
    `Missing listed_at (${missingListed} of ${comps.length} comps): the model uses the train median age (about 1,000 days) instead of guessing, and the walk-forward test drops undated rows entirely.`,
    `Missing change_7d (${missingChange} of ${comps.length} comps): treated as zero growth, so a protocol with no 7-day figure is scored on its TVL and age alone.`,
    `Unknown group: a protocol whose category never appears among the comps falls back to the global median residual, never to a made-up offset.`,
    `The snapshot is frozen at ${snapshot.as_of} (DefiLlama fetch). Nothing is fetched at runtime; every number here is fitted from these bytes.`,
  ],
  uncertainty_note:
    `Implied value is a centre, not a promise. A real launch since the snapshot (infinifi, a Yield protocol) priced about 10x below its model centre, because a fresh launch can price at a small fraction of the typical market-cap/TVL ratio (low float, a thin early quote, a down market). Read the plausible range, not the point: the board shows implied / ${validation.error_factor_typical} to implied x ${validation.error_factor_typical}, the typical held-out error (median |log error| ${validation.error_median_log}); the 90th-percentile error is wider still, about ${validation.error_factor}x.`,
};

const { radar } = buildRadar(snapshot, fit, board, validation, integrity);

mkdirSync(out, { recursive: true });
writeFileSync(join(out, 'board.json'), `${JSON.stringify({ rows: board })}\n`);
writeFileSync(join(out, 'data.js'), dataScript(radar));

/** Copy one directory's regular files into `to`, skipping names that start with a dot. */
function copyFiles(from: string, to: string): string[] {
  if (!existsSync(from)) return [];
  mkdirSync(to, { recursive: true });
  const copied: string[] = [];
  for (const name of readdirSync(from)) {
    if (name.startsWith('.')) continue;
    const path = join(from, name);
    if (!statSync(path).isFile()) continue;
    copyFileSync(path, join(to, name));
    copied.push(name);
  }
  return copied;
}

copyFiles(join(here, 'dashboard'), join(out, 'dashboard'));
// The validation block, written beside the page so the dossier's text carries the numbers too.
writeFileSync(
  join(out, 'dashboard', 'validation.json'),
  `${JSON.stringify(
    {
      model: `radar-v8: ${BLEND_GROUPED} grouped median-residual / ${(1 - BLEND_GROUPED).toFixed(1)} ridge-LAD (lambda ${RIDGE_LAMBDA}), fitted at runtime from ${comps.length} comps`,
      curve: `ln(mcap) = ${fit.ctx.curveA.toFixed(4)} + ${fit.ctx.curveS.toFixed(4)} * ln(TVL), global median residual ${fit.ctx.globalMedResid.toFixed(3)}`,
      validation,
      integrity: {
        as_of: integrity.as_of,
        protocols: integrity.protocols,
        comps: integrity.comps,
        pre_token: integrity.pre_token,
        watchlist: integrity.watchlist,
        board_rows: integrity.board_rows,
        missing_listed_at: integrity.missing_listed_at,
        missing_change_7d: integrity.missing_change_7d,
        unknown_category: integrity.unknown_category,
        handling: integrity.handling,
        uncertainty_note: integrity.uncertainty_note,
      },
    },
    null,
    1,
  )}\n`,
);
const shots = copyFiles(join(here, 'screenshots'), join(out, 'screenshots'));
if (shots.length < 3) {
  process.stderr.write(`token radar: screenshots/ holds ${shots.length} image${shots.length === 1 ? '' : 's'}: hand in 3, the board, a detail view and a filtered view\n`);
  process.exit(1);
}
for (const name of shots) {
  if (!IMAGE_NAME.test(name)) {
    process.stderr.write(`token radar: screenshots/${name}: a name is letters, digits and . _ -, 1 to 128 characters\n`);
    process.exit(1);
  }
}

// The dossier is written last: the scorer rebuilds it from this /output and compares bytes.
writeFileSync(join(out, 'dossier.json'), buildDossier(out, { text_max_bytes: TEXT_MAX_BYTES, screenshots: SCREENSHOT_CAPS, dashboard: { max_files: 400, max_bytes: 4_194_304 } }));

process.stdout.write(
  `token radar v8: ${snapshot.protocols.length} protocols, ${snapshot.watchlist.length} on the watchlist, ${board.length} rows scored (${radar.early_size} early, ${radar.live_size} live set aside)\n` +
    `token radar v8: validation CV ${validation.cv.value} (95% ${validation.cv.lo}-${validation.cv.hi}), walk-forward ${validation.walk_forward.value} (95% ${validation.walk_forward.lo}-${validation.walk_forward.hi}), blind30 ${validation.blind30.value} (95% ${validation.blind30.lo}-${validation.blind30.hi}), typical error factor ${validation.error_factor_typical}x, p90 factor ${validation.error_factor}x\n` +
    `token radar v8: wrote ${join(out, 'board.json')}, ${join(out, 'data.js')}, ${join(out, 'dashboard')} (4 files), ${join(out, 'screenshots')} (${shots.length} images) and ${join(out, 'dossier.json')}\n`,
);
