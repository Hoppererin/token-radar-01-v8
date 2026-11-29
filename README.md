# Token Radar v8

[![make.fun](https://make.fun/bounty/token-radar-01.svg?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/bounty/token-radar-01/rank.svg?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/bounty/token-radar-01/reward.svg?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

**Token Radar v8** — a pre-token protocol radar: 200 pre-token protocols ranked by
implied value, with peer odds, held-out validation and costed farm verdicts.

## What it does

Given the sealed snapshot (`/input/snapshot.json`, 758 protocols from DefiLlama,
as of 2026-11-14), it fits one model on the snapshot's own 128 token-bearing
protocols and ranks the 40 watchlist pre-token protocols plus 160 early
high-TVL pre-token protocols (200 rows) by implied market value.

**Model** — the v5 blend, kept because it sits at the data noise floor:
`0.7 × grouped median-residual + 0.3 × ridge-LAD (λ=10, 40 IRLS rounds)`.
The grouped model is a global OLS curve `ln(mcap) = 6.96 + 0.52·ln(TVL)` plus
shrunk per-group median residuals (26 pooled groups). The ridge-LAD model
uses 12 standardised numerics (ln TVL, pooled-group one-hots, 7-day growth,
log age, ln chain count, 8 chain flags).

**What v8 adds** — presentation, integrity and verdicts, the pattern the top
entries share:

- **Held-out validation ×2, with 95% intervals**, computed at runtime from
  this run's own model: 5-fold CV × 5 seeds, walk-forward (oldest 70% train,
  newest 30% test), and 30 blind 17-protocol holdouts. Shown in the dashboard
  and written to `dashboard/validation.json`.
- **Peer-based odds** — every row is placed against its category peers
  (median + IQR of the realised market-cap/TVL ratio), so the verdict is a
  peer-relative judgement, not a raw implied value.
- **Integrity strip** — data coverage, the 33/128 comps missing `listed_at`,
  the snapshot's staleness (as of 2026-11-14), and exactly how each gap is
  handled (median age, zero growth, global fallback — never a guess).
- **Costed farm verdicts** — FARM / WATCH / SKIP from rank + peer percentile +
  data quality, each with capital + gas + hold days, and an
  **order-of-magnitude uncertainty warning**: implied value is a centre, not a
  promise. A real launch since the snapshot (infinifi) priced ~10× below its
  model centre. The board shows a plausible range (implied / 3.5× to
  implied × 3.5×, the typical held-out error), not a point estimate.

## Validation (this run)

| Protocol | Median abs log error | 95% interval |
| --- | --- | --- |
| 5-fold CV × 5 seeds | 1.255 | 1.136 – 1.373 |
| Walk-forward | 1.050 | 0.714 – 1.756 |
| Blind holdout ×30 | 1.233 | 1.106 – 1.360 |

v5 (Python, same model): CV 1.3038, WF 1.0505, blind30 1.2090. The walk-forward
matches exactly; CV and blind30 sit within seed noise (±0.05 at n=128).
17% of held-out launches land within 30% of the prediction; the typical error
is 1.254 in log terms (≈3.5× on value), the 90th-percentile error is 3.215
(≈24.9×).

## Run it

```sh
node main.ts --input <snapshot.json|directory> --output <dir>
```

With no arguments it reads `/input/snapshot.json` and writes `/output`
(and honours `MAKEFUN_OUTPUT_DIR`). Node 22+, standard library only.
Writes `board.json`, `data.js`, `dashboard/` (the page, its script, its
style and `validation.json`), `screenshots/` and `dossier.json`.

## Structure

- `main.ts` — entrypoint: fit, validate, build the board, write the output.
- `lib/model.ts` — the model, the board, the peer stats, the verdicts.
- `lib/validate.ts` — the held-out validation protocol (deterministic, seeded).
- `vendor/makefun-board.ts` — make.fun's dossier library, copied from the kit.
- `dashboard/` — the page: board, detail view, validation panel, integrity
  strip, live-token comparison.
- `screenshots/` — board, detail, validation and filtered views.
