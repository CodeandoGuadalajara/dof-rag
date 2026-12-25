# Phase 1: Spark draft and Agentic review

## Complete-edition pilot — 24 December 2026

Completed `var/ocr100-v1/pipeline-1000-v1/`. Start with `batch/index.md`, `audit.json` (including per-edition counts), `timing.json`, `preparation.json`, `selection.json`, `inputs.json` and `restoration-proof.json`. The queue was read-only. `prepare.py` selected three whole MAT editions from distinct years per decade, seed 20261224, only all-OCR editions, excluding earlier samples by source ID/hash. The initial 188-page 1980s quota yielded no match in 100,000 draws; moved four pages from 1990s to 1980s before freezing. Quotas approximate archive page weights. This is a clustered pilot, not a random page sample: 02081994-MAT contributes 280 pages. No VES coverage, gold CER or verified pages.

| Decade | Inputs | Full retries | Manual only | API held | Unverified |
|---|---:|---:|---:|---:|---:|
|1930s|76|1|8|1|67|
|1940s|72|0|4|1|67|
|1950s|64|0|20|1|43|
|1960s|72|5|33|4|35|
|1970s|116|2|50|3|63|
|1980s|192|16|51|20|121|
|1990s|408|26|35|28|345|
|Total|1,000|50|201|58|741|

Retries overlap the last three columns. Holds include 10 controls, not 58 confirmed errors. No API calls, replacement, promotion or training. The CPU phase used Poppler 24.02 at 300 DPI and the frozen Pleias line/page and four-view orientation rule. Stopped six-worker preparation as memory approached its guard (17.5 GiB peak), verified 676 completed rows and preserved six partial PNGs in `interrupted/`. `resume.py` completed the other 324 with three workers recycled every 90 pages (5.5 GiB peak). All 1,000 input hashes distinct. Only 02081994-MAT-p0044 rotated 90° clockwise; `orientation-check.jpg` includes the rotation and 26 uncertain/disagreeing pages. Not full orientation certification.

Single-engine live parent `dof-ocr-1000-live-v1`, invocation `e0221899782b4072bdc79874fadef9b2`, 11:48:00–13:10:26 CST. Ten 100-page batches: 3,988.24 s; 50 full retries: 635.72 s. Prompt lengths 5,051–5,146 and 9,134–10,342 respectively. Including routing and assembly 4.630 s/input; 4.759 with preflight and engine overhead; ~5.371 adding 611 s active CPU preparation (excludes interruption gap, selection, restoration and review). GPU power samples averaged 47.28 W, not whole-machine power. Minimum sampled available memory 59.53 GiB. Restoration and automatic audit succeeded; independently verified loopback, health, idle, services and native-only GPU. Do not relaunch in place.

997 primary Markdown drafts, 49 full retry drafts. All three primary length failures retried. Visual spot checks:

- `31101984-MAT-p0012`: full response stopped but the printed multi-column tariff codes still have unreliable separators and alignment.
- `31101984-MAT-p0061`: both outputs truncated; repeated number headers, then invented judicial boilerplate on a badly faded table. No draft; review the source and try targeted crops in a separate approved attempt.
- `02081991-MAT-p0049`: full retry captured several amounts but omitted the printed current-assets subtotal and placed a repeated deposit amount on the liabilities side. Preserve, do not replace.
- Three nearly blank 19111985-MAT pages (18, 38, 40) returned `NO_CONTENT_HERE`; 02081994-MAT pp41–43 include maps, not just the OCR descriptions. Preserve scans and audit figures, controls and silent omissions before scaling. The 5 s **accepted** page target remains unproven.

## Single-engine Spark pilot — 24 December 2026

**Preferred for the next bounded pilot:** load the full-resolution engine once and pass `mm_processor_kwargs` only to the primary `llm.chat` request (4,096 image tokens). Omit the override on retries. Keep the same worker alive while the CPU coordinator selects pages. `var/ocr100-v1/pipeline-live-v2/engine.json` is the actual engine configuration; arm `settings.json` files describe effective request settings. `test_handoff.py` exercises the two budgets with cached responses and the real offline coordinator. `batch/index.md` links the results. Do not relaunch this single-use attempt.

- Unit `dof-ocr-pipeline-live-v2`, invocation `4e3baa89012b4e7b9db657bffc64a98b`, 10:57:05–11:10:29 CST. All 100 primary and 5 retry prompt lengths matched their respective reference runs. All 105 Markdown files matched live v1 byte for byte, as did the routing plan and summary. No rejected generations. CER v2 3.844% on 48 provisional references. No new uploads, promotions or human verification.
- Primary 417.95 s, retries 75.23 s, routing + assembly 0.86 s = 494.04 s total processing. Through assembly including preflight, pause and worker overhead: 619.45 vs 708.44 s (88.99 s saved, 12.6%). Through automatic restoration: about 804 vs 894 s. The gain was mostly avoided initialization, not faster decoding. Neither time establishes five seconds per quality-accepted page. Timings exclude original rendering and orientation screening.
- `timing.json`, `offline-scores.json`, `restoration-proof.json`, `memory-samples.jsonl`, `primary.log` (both batches) and `plan.json` retained. Minimum sampled available memory 60.95 GiB. Production healthy, idle, loopback-only, scheduler and web active independently verified. Future work: measure a larger, separately approved run to amortize setup, with independent checks for missed errors.

## Live Spark pipeline — 24 December 2026

`var/ocr100-v1/pipeline-live-v1/` is a completed, single-use attempt. Start at `batch/index.md`. The guarded `manage.py` drove `ocr_pipeline.staged` and ran `trial.py` successively on exactly the 100 frozen development pages and the 5 requested retries. No new API jobs. Unit `dof-ocr-pipeline-live-v1`, invocation `63e637d2164645fa913a6b3302f1ba13`, 09:43:01–09:57:55 CST. `plan.json` pins 862 files; `timing.json`, `offline-scores.json`, `memory-samples.jsonl`, `restoration-proof.json` and logs preserve the evidence. Production healthy/not warming, loopback, web and scheduler independently verified after automatic restoration. Do not reuse this directory or start the worker directly.

- 419.82 s primary + 75.09 s retries + 0.83 s routing/assembly = 495.75 s, **4.96 s per input excluding startup**, with no rendering or human QA. Worker processes including setup, smoke and teardown took 534.78 and 164.77 s. Measured through assembly including preflight and pause: 708.44 s (7.08 s/input); approximately 894 s through production recovery (8.94 s/input). No verified throughput claim.
- Zero generation rejections. All 100 primary Markdown files matched the prior 4K run exactly. CER v2 3.844% on 48 provisional references only, 521/562 identifier hits. Three of five full retries differed from the prior larger full batch. On four referenced retry pages the total edits went from 339 to 336, but 1930-p29 went from 41 to 46 while gaining two identifier matches. No replacements.
- 64 unverified, 30 manual-only, 5 cached Agentic reviews, 1 approval hold (rotated 1999 tariff). The next throughput experiment should avoid paying for a second engine startup for only five pages, without dropping unresolved issues.

## Bounded coordinator

Current replay: `var/ocr-pipeline-dev-v2/index.md` (100 development pages) and `var/ocr-pipeline-hold-v2/index.md` (70 other editions). These are separate from the old 30+70 Agentic sample below. Run from `dof-rag/`:

```sh
.venv/bin/python -m scripts.ocr_pipeline dev var/ocr-pipeline-dev-v2
.venv/bin/python -m scripts.ocr_pipeline hold var/ocr-pipeline-hold-v2
```

Default is offline replay, not fresh inference. The coordinator checks source scans, orientation, Spark settings, dtype manifest, prompt and page hashes. It selects at most 5% full retries and escalates to exact-image cached Agentic evidence or `api-hold.json` (zero upload allowance). The top ceil(13% of batch) remaining pages by digit count are added to manual review without using Pleias, changing retries or increasing hosted requests. `summary.json` marks completed assembly, not acceptance. Reports and drafts support the separate `ocr_phase1 review` command below; recorded decisions never mutate the reports. Replaying compares bytes and refuses changes. Use a fresh directory for changed inputs, code or evidence. Never edit a generated draft in place.

For a **separate staged attempt**, add `--staged` and use a new directory. The first invocation emits `primary-request.json`. A separately authorized, isolated native worker must supply `primary/` with the exact requested page IDs, native settings, weights, responses and `wall.json` written last. Repeat the same command to emit `retry-request.json`; supply only those IDs under `full/`, then repeat for assembly. The CLI does not launch or stop services, reserve credits, submit API requests or promote corpus pages. Do not use the archived benchmark launchers in place; their page lists and destinations are fixed. The live pilot above automated this handoff for the frozen 100 only. New uploads still require a separately approved budget and ledger.

Results: 170 original drafts, 8 selected full comparisons, 9 cached Agentic reviews, 1 approval hold (rotated 1999 tariff), 47 manual-only and 113 unverified. On holdout, 19/34 Spark digit disagreements still had no alert. No verified-page cost or bulk-processing qualification.

Open `var/ocr-phase1-v2/index.md` locally. This is a private, offline replay of the completed Agentic pilot (30 risk-selected cached pages and 70 holdout pages), not the frozen 100 or a random sample. V1 missed the multiline cell association on the 1960 page; v2 compares individual cell lines. Both attempts are retained. No credentials, services or Mac required.

From `dof-rag/`, use a **new** directory for a new attempt:

```sh
.venv/bin/python -m scripts.ocr_phase1 var/ocr-phase1-v3 build
```

The builder reads the existing ledger in read-only mode, checks the page and responses, copies the 4,096-image-token Spark Markdown byte for byte, and compares it to full-resolution Spark and LlamaParse Agentic. It does not initiate inference, submit jobs, edit the ledger, combine readings or promote pages. Both Spark runs use OCRia MLP FP8 K3 C32. The hosted model revision is unknown. See `ocr-agentic-pilot.md` for the closed spending limit. Future live jobs need separate approval and a new budget. Full-resolution evidence on every page is available here only because benchmarks already ran.

## Review

Open the scan first. Each JSON finding is `[kind, source, evidence]`. Comparisons put the Spark draft first and the named alternative second. Token ranges are zero-based, end-exclusive in whitespace/markup-normalized text, not image coordinates. Tables use one-based table numbers, first-column labels and explicit headers or column numbers. Check all relationships visually; split tables, row spans, missing labels and different formatting can cause false alarms. Pipe tables get a manual flag. Block changes and reordered eight-token runs are hints, not proof of omission. Arithmetic currently checks only the investment minus reserve pattern, with exact decimal cents. The printed document may itself be inconsistent.

- Red: potential placement, block, order, legal, date, arithmetic or invalid-output issue.
- Orange: other number, table or repetition flags. Yellow: other text differences. Green: no detected issue, **not verified**.
- The Mac is optional for a manual third opinion. Do not share writable databases. Use the original scan, never a majority vote.

After inspecting a page, record a decision with the actual reviewer and rationale:

```sh
.venv/bin/python -m scripts.ocr_phase1 var/ocr-phase1-v2 review PAGE_ID uncertain 'REVIEWER' 'REASON'
```

Statuses: `uncertain`, `needs-correction`, `verified` (only after checking the entire draft against the source). `decisions/PAGE_ID/` contains separate timestamped records bound to the report hash. The static index and original pending report never change. No correction or training eligibility follows automatically.

V2: 42 red, 37 orange, 21 yellow. 100 drafts and links checked. Review flags overlap; these are not error rates. The replay time excludes extraction, hosted jobs, retries and human review. Before scaling, audit false positives and misses, including low-priority pages, and measure end-to-end time per accepted page.

## Selective routing replay (2026-12-23)

From `dof-rag/`, choose new private output directories. Example using existing attempts only:

```sh
b=var/ocr100-v1
.venv/bin/python -m scripts.ocr_route "$b/native-v12/cap4096" var/ocr-route-next-plan
.venv/bin/python -m scripts.ocr_route "$b/native-v12/cap4096" var/ocr-route-next-review \
  --plan var/ocr-route-next-plan/plan.json --retries "$b/native-v10/k3-c32"
```

Use a complete, frozen batch directory (`<id>/response.json`, `result.json`, `page.md`). The first command looks only at Spark drafts. `retry.json` requests at most floor(N/20) full-resolution pages. Priority: failed generation, critical single-source checks, table defects, density. Additional flagged pages remain visible even over budget. One unflagged control per full hundred is selected by image hash when available. The second command checks the plan and consumes selected full-resolution responses only; missing retries stay pending. It consults same-image Agentic evidence for critical or numeric disputes, controls and high-risk cases. `results.json` retains the findings. `api-hold.json` is **not** a submission authorization. No GPU launcher, network call or new spending ledger here. Never submit on the exhausted pilot. A future guarded worker needs the original input manifest and a separately authorized budget. `unchecked` is not green or verified.

| Replay | Full selected | Cached Agentic | API held | Manual only | Unverified |
|---|---:|---:|---:|---:|---:|
| `var/ocr-route-dev-v2` (100) | 5 | 5 | 1 | 17 | 77 |
| `var/ocr-route-hold-v2` (70) | 3 | 4 | 0 | 7 | 59 |

Holdout roots: `native-v13/hold-cap4096` and `native-v11/hold-k3-c32`. The rotated 1999-p48 tariff is held because the original hosted scan has a different hash. V1 plans matched v2 exactly; v2 also checks the original hosted cache for controls. No fresh throughput measurement. The old 13.83 s retry average gives 4.88 s/attempt at 5%, excluding all QA, setup and small-batch effects.

**Not an acceptance gate.** After freezing the routes, comparing every 4K/full pair with `ocr_agentic_review.digits` found 39 differing pages in development (25 unflagged) and 34 in holdout (26 unflagged). Disagreements are not verified errors. These pages have informed rule design; use new editions for independent validation.

Targeted scan checks, not complete transcriptions:

- 07051960-MAT-p0015: 66—67 aligns to 1289, not the 1288 reported by both 4K and Agentic. Selected full retry catches this.
- 24051957-MAT-p0021: reserve and subtotal are in distinct columns. The shared 70,000.00 mismatch needs review; damaged gross amount remains unresolved.
- 21091982-MAT-p0030: printed `5o. Fracción XXI`, not full's `50.`. The updated comparator escalates that ordinal if a second reading exists; first pass alone misses the disagreement.
- 15011999-MAT-p0049: the scan reads `trasmitió` as Agentic reports, not Spark's `transmitió`. No first-pass risk signal.
- 15011991-MAT-p0022: hosted header pipes are not printed. 19101981-MAT-p0092: a dot is visible after 19. Neither spot check certifies the page.

Keep independent random audits and manual escalation. Do not extrapolate precision, recall or acceptance from this selected sample.

## Optional Pleias CPU screen (2026-12-23)

`var/ocr-pleias-check-v1/` contains 95 links to hash-matched historical CPU outputs and 75 fresh CPU attempts (5 corrected orientations and 70 holdout pages). `scripts/ocr_pleias_cpu.py` builds this private cache in a new destination with the `pleias-v1/venv` interpreter. The bounded service `dof-pleias-verify-v1` used CPUQuota=400%, MemoryMax=6G, MemorySwapMax=0, CUDA hidden. Fresh predictions took 81.19 s, service 82.43 s, 2.0G peak and zero service swap. No GPU work.

To replay from the existing cache, append `--pleias var/ocr-pleias-check-v1` to **both** router commands above with new destinations. Without that argument routing is unchanged. Only previously unflagged, non-control pages are screened. Compare multisets of two-or-more-digit runs, ignoring order and HTML markup. At least four unmatched runs **on each side** adds manual review only. `cpu-review.json` retains counts, not inferred corrections. This development-selected diagnostic misses one-digit errors, single substitutions and reordered values. It cannot certify any page.

Frozen results: `var/ocr-route-cpu-{dev,hold}-v1/{plan,retry,results,coverage,cpu-review}.json`. Retry manifests unchanged. Development: 13 extra pages, including 8 of 25 previously missed Spark digit-disagreement pages. On the 48 provisional references, flagged pages now contain 26 of 41 missing identifier hits vs 8 previously; 8 of the 18 added misses are on one 1950 page. No transcription was changed. Holdout: 10 extra pages, 7 of 26 previously missed digit disagreements, 19 still unflagged. No holdout reference CER. These are page-level associations, not confirmed faults or evidence that Pleias found the specific disputed run.

As a no-inference control, rank previously unflagged pages by descending Spark digit-run count (ties in original plan order), taking the same 13/10 pages. This adds 5/7 disagreement pages and 17 missing development identifier hits. Pleias therefore ties the simpler control on holdout at this workload. CPU time for 77 screened development pages totals 67.43 s from stored timings, about 0.67 s per original if serialized. Do not add this pass by default or assume concurrent costs disappear. Compare on fresh reviewed editions before selecting a policy.

## Corpus Git import of the 1,000-page pilot (2026-12-24)

`scripts/ocr_corpus_batch.py` imported `var/ocr100-v1/pipeline-1000-v1` into `../dof-ocr-corpus` after verifying all 21 source PDFs, 1,000 input image hashes, response hashes and byte-identical `page.md == response.text` drafts (Poppler 300 DPI). Three local commits on `main`:

- `9b270e870b2f0d509a58666d1acc40c01a97b87d`: 997 exact primary Markdown files under `pages/`, 1,000 provenance records under `provenance/`, and the three rejected primary texts under `attempts/pipeline-1000-v1/primary/*.txt` (no `pages/*.md` fabricated for failures).
- `6081b237cd7f0b7fc7be4242f55ebe596fb4a876`: 49 full-resolution retry candidate Markdown files plus 50 retry provenance records under `attempts/pipeline-1000-v1/full/`; zero retries promoted over primary pages.
- `4a2fb7a0084c36ba424207751ffbd1436b01eb8d`: per-page anchors referencing the first commit and `extractions/batches/pipeline-1000-v1.json`.

Every entry remains `human_review: pending`, `quality_verified: false`, `training_eligible: false`. Pre-existing untracked `provenance/**/source.json` download receipts and unrelated files were left untouched and unstaged. The importer refuses pre-existing target paths, staged changes or byte changes, takes the existing `.git/ocr-promotion.lock`, and can preflight with `--dry-run`. Tests: `tests/test_ocr_corpus_batch.py`.

## Offline visual calibration of the 1,000-page pilot (2026-12-24)

Full audit report and per-page JSON: `var/ocr100-v1/audit-1000-v1/report.md` (manifest seed `20261224`). No GPU, API spend, or mutation of pilot originals/corpus commits.

- 24 random zero-flag `unverified` pages: **7/24** had crop-verified substantive errors (29.2% unweighted; 23.9% reweighted to pilot decade weights) — 1 date month (`mayo`→`marzo`), 1 law title (`Expendios`→`Gastos`), 1 regulatory word (`vidriado`→`vidrio`), 1 beneficiary name (`Teódulo`→`Teófilo`), 1 cross-column block-order inversion, 2 hybrid thousands-separator corruptions. 5 blind controls were 0/5 substantively wrong (7/29 = 24.1% combined).
- All 3 `NO_CONTENT_HERE` outputs were true blanks (interior ink ≤0.00004 vs 0.02238 next-lowest of all 1,000 pages). Model blank detection had no false blanks in 1,000; policy should convert verified blank sentinels to an explicit blank status, not corpus text.
- 3 map pages (`02081994-MAT` pp41–43) were zero-flag `unverified` yet only contain `![drawing: ...]` and omit all street/lot labels. Maps require scan linkage and visual review, not text-only acceptance.
- `31101984-MAT-p0061` has severe mirror-image bleed-through and is visually illegible in most front rows; keep quarantined/held, not repeatedly retried on the same whole-page budgets.

Added single-source `inspect()` checks `number-format` (mixed `.` and `,` thousands groups before `.dd`, excluding clean US/EU formats) and `figure` (`![drawing/map/diagram/plano...]`). Both are priority-1 `manual`/orange flags: no extra full retries or API holds. On the frozen pilot they move 19 previously `unverified` pages to `manual` (14 + 5), catching the 2 separator pages and 5 figure pages, but not the 4 semantic substitutions or 1 order inversion — cross-engine or visual review remains necessary. 26 targeted tests pass; Ruff clean. Cost per quality-accepted page is still above 5 s and unproven.

## Offline 50-retry cross-engine audit (2026-12-24)

Full report and structured JSON: `var/ocr100-v1/audit-1000-v1/retries-report.md` and `retries-audit.json`. Read-only across all 50 full-resolution retries (`pipeline-1000-v1/batch/primary` 4K vs `full` native resolution); all 50 image and response SHA-256 hashes verified. No GPU, no API spend, no changes to `pipeline-1000-v1/` or `../dof-ocr-corpus`.

- 3 primary-failed (`02081991-MAT-p0049`, `31101984-MAT-p0012`, `31101984-MAT-p0061`) carried forward; 47 paired completed.
- Native-resolution crop verification across **20 stratified non-failed retry pages** spanning all 8 retry editions: **`full_fixes_4k`: 9**, **`4k_right_full_regresses`: 2**, **`both_wrong`: 5**, **`cosmetic_or_formatting`: 4**.
  - Notable Full wins: recovered both dropped `$ 872` balance-sheet figures (`15011993-MAT-p0057`), un-interleaved a 32-entry 2-column index (`27111986-MAT-p0021`), recovered 2 dropped legal edictos after a 4K repeat loop (`31101984-MAT-p0035`), fixed `rowspan` shifts (`02081994-MAT-p0161`), and fixed `0.1960`→`0.1969` (`22121938-MAT-p0004`).
  - Notable Full regressions: silently dropped **28 of 70** tariff codes (`31101984-MAT-p0017`) and silently regularized a printed typesetter misprint `16.913`→`15.913` (`23041969-MAT-p0005`). Blind auto-replacement in either direction is unsafe.
  - Shared blind spot on plain-identical `02081994-MAT-p0126`: both passes read underlined commas as dots (`N$ 2.872.32`, `341.804.68`, `N$ 7.739.980.61`).
- Inside the **58 total API holds** (48 retry-originated + 10 blind controls): 34 substantive disputes (`02081994-MAT-p0216` likely header/logo reorder), 3 failed generations (`31101984-MAT-p0061` illegible mirror bleed-through), 10 blind controls (0/5 errors in prior audit), and 11 coarse-trigger holds (4 `prio>=3` text/table-meta, 3 header-typo `placement` reds, 2 header/footer `number` moves, 1 plain-identical, 1 raw-identical). Three of those 11 carried real errors (`p0044` vertical headers, `p0126` underlined commas, `19071972-MAT-p0010` `expropia`/`expropiará`). No changes were made to `ocr_route.py` escalation policy pending user decision.

Added non-critical `blank` check to `scripts/ocr_phase1.py` `inspect()` (`clean.strip() == "NO_CONTENT_HERE"` → priority-1 `manual`/orange, zero extra retries or API holds). Verified across all 997 primary drafts in `pipeline-1000-v1/batch/primary/`: matches exactly `19111985-MAT-p0018`, `p0038`, `p0040`.

## Tightened routing and bounded 40-page Agentic batch (2026-12-24)

Tightened `scripts/ocr_route.py` escalation rules (tests in `tests/test_ocr_route.py`):
- Blind `control` pages stay `manual` (no API hold).
- `priority == 3` (`table`) pages with a completed `full` retry only escalate on non-trivial cross-pass differences: `plain()` differs AND either a non-typo-only `CRITICAL` finding, a `full` `number` diff, or a table-count / column-count `_shape_diff` (ignoring +1 decorative dash rows like `23041969-MAT-p0004`).
- Header/label-typo-only `placement` cascades stay `manual` when no other critical/number/shape difference exists.
- Un-retried `priority >= 3`, `priority >= 4`, `failed`, and `retry-failed` pages still escalate.

On `pipeline-1000-v1`'s frozen `batch/plan.json`, this cut API holds from **58 to 41** (plus excluding quarantined mirror bleed-through `31101984-MAT-p0061` → **40 queued**).

Added reusable bounded runner `scripts/ocr_agentic_batch.py` (`prepare`/`status`/`submit`/`report`, tests in `tests/test_ocr_agentic_batch.py`) and executed `var/ocr-review-agentic-1000-v1/` (hard cap 400 credits, separate from the closed 700-credit `var/ocr-review-agentic-v1/` pilot):
- **40/40 completed**, `400 confirmed + 0 reserved`, projected remaining balance **17,600 credits** (not live-verified; reset 2027-01-18).
- Offline 3-way report (`var/ocr-review-agentic-1000-v1/index.md`, `summary.json`): digit agreement `neither: 31`, `both: 6`, `4K: 3`, `full: 0`; reconcile levels `red: 38`, `orange: 2`.
- Hard-page spot checks confirm Agentic adds real recovery without replacing scan-grounded review:
  - Rescued: `02081991-MAT-p0049` (recovered omitted `22'587,911,938.56` subtotal, though `15'791,450.00` still appears twice), `31101984-MAT-p0017` (all **70** tariff codes vs Full's 42), `31101984-MAT-p0035` (all 4 edictos once each), `15011993-MAT-p0057` (all 3 `$ 872` values), `31101984-MAT-p0058` (`120950`/`120953`/`121150`/`130044`, though missed `121160`), `31101984-MAT-p0062` (avoided 4K `Caixa` and Full `6F1`).
  - Shared/wrong: `22121938-MAT-p0004` (matched 4K's wrong `0.1960` vs Full's printed `0.1969`), `23041969-MAT-p0005` (matched Full's regularized `15.913` vs printed misprint `16.913`), `02081994-MAT-p0044` (also hallucinated vertical headers `D. XMAS.` / `J. COMERCIO.` / `I.V.` and row-5 `C`).
- No outputs promoted or substituted in `../dof-ocr-corpus` (primary pages untouched).
- Archived all 40 Agentic outputs as immutable second-opinion candidates via `scripts/ocr_corpus_batch.py --agentic`:
  - `523ebd3091e709448a036e9777468046ca5df2d4`: `attempts/pipeline-1000-v1/agentic/*.{md,json}` (40 pages).
  - `f8ae557c0920393108be70dd6de913d234bf3767`: `extractions/batches/pipeline-1000-v1-agentic.json` anchor (`promoted: 0`, `credits_charged: 400`).

## Reusable Pipelined CPU+GPU Runner & 3×1,000-Page Runs (2026-12-25)

Consolidated the single-use `pipeline-1000-v1` scripts into reusable, unit-tested code under `scripts/`:

- `scripts/ocr_prep_worker.py` (stdlib-only top level; `prep` runs in `pleias-v1/venv` with `CUDA_VISIBLE_DEVICES=""`): disjoint edition selection from read-only `queue.sqlite`, deterministic chunk manifests, 3 recycled workers (`recycle=90`), `--max-ahead 2` backpressure, atomic `chunks/chunk-NNN.ready.json` publishing, safe resume with orphan PNG quarantine in `interrupted/`.
- `scripts/ocr_gpu_worker.py` (stdlib-only top level; runs in `runtime-inkling-r2/venv` with `DOF_ISOLATED_OCR=yes`): single warm full-resolution OCRia-1 engine with `gpu_memory_utilization=0.70` (startup check only; `kv_cache_memory_bytes=36 GiB` unchanged), overlapping engine load with chunk 0 CPU prep, 4K primary cap per request, `weights.json` without trailing newline, staged `ocr_pipeline.py --manifest` routing, and same-engine full-resolution retries.
- `scripts/ocr_run_batch.py`: managed systemd guard (`ExecStopPost` restoration, `KillMode=control-group`, `MemorySwapMax=0`), concurrent CPU+GPU supervision with `stop.flag` abort propagation, memory/swap/power monitoring, generalized `audit()`, and `systemd-cmd` dry preview.
- `scripts/ocr_pipeline.py`: added `manifest_inputs()`, `staged_manifest()`, and `--manifest` CLI support (frozen `dev`/`hold` behavior unchanged). `scripts/ocr_corpus_batch.py`: guarded `batch/full/` iteration for 0-retry batches.
- `tests/test_ocr_pipelined_runner.py`: offline unit & multi-process overlap tests (39/39 OCR tests + Ruff passing).

Failed startup attempt `var/ocr100-v1/pipeline-pipelined-1000-v1/` is preserved untouched: default `gpu_memory_utilization=0.92` (`111.95 GiB`) rejected `107.82 GiB` free unified memory while 3 concurrent Pleias workers ran; abort propagation stopped CPU prep and `ExecStopPost` restored TensorFold 1.1.4 cleanly.

### Measured Results (all `quotas=[72,72,64,72,120,192,408]`, `per_decade=3`, `0` API credits)

| Batch | Editions / Pages | Drafts / Failed / Retries | Rotations | Processing s/in | End-to-end incl. CPU s/in | CPU wait (total) | CPU active | Min Free RAM | Mean GPU W | States (`unv / man / api-hold`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pipeline-1000-v1` (serial baseline) | 21 / 1,000 | 997 / 3 / 50 | 1 | 4.63 | 5.37 | 611 s (serial) | 611 s | — | — | 741 / 201 / 58 (41 tightened) |
| `pipeline-pipelined-1000-v2` (seed `20261225`) | 21 / 1,000 | 997 / 3 / 50 | 145 | 5.03 | 5.16 | 11.26 s | 1,293.9 s | 52.35 GiB | 45.7 W | 694 / 266 / 40 |
| `pipeline-overnight-20261225-b1` (seed `202612251`) | 21 / 1,000 | 999 / 1 / 45 | 110 | 4.25 | 4.38 | 2.25 s | 1,311.8 s | 53.79 GiB | 47.2 W | 725 / 241 / 34 |
| `pipeline-overnight-20261225-b2` (seed `202612252`) | 21 / 1,000 | 997 / 3 / 50 | 201 | 4.63 | 4.76 | 4.76 s | 1,286.3 s | 52.40 GiB | 47.0 W | 699 / 263 / 38 |

Primary length/repetition failures:
- `pipeline-pipelined-1000-v2`: `28081936-MAT-p0009` (recovered), `30081978-MAT-p0005` (recovered), `29041957-MAT-p0003` (truncated twice).
- `pipeline-overnight-20261225-b1`: `16081969-MAT-p0002` (recovered); `18071980-MAT-p0010` full-res retry also hit length.
- `pipeline-overnight-20261225-b2`: `27091930-MAT-p0009` (recovered), `21101999-MAT-p0130` (`empty-cell repetition`, recovered), `18081969-MAT-p0004` (truncated twice).

Overlapping absorbed ~65 minutes of CPU rendering/orientation across 3,000 pages (`18.27 s` total CPU wait). Across the 3 pipelined runs, mean end-to-end cost was **4.77 s/input** (operational/processing cost only, not quality-accepted page cost). No reference CER or archive-scale authorization is claimed.

### `dof-ocr-corpus` Commits (local `main`, 9 commits ahead of `origin/main`, unpushed, zero local paths)

- `pipeline-pipelined-1000-v2`: `600e598` (primary, 997), `ba0948c` (50 retries), `fd0b3f8` (anchor).
- `pipeline-overnight-20261225-b1`: `f894461` (primary, 999), `38f8cfd` (45 retries), `677eb3f` (anchor).
- `pipeline-overnight-20261225-b2`: `ab7fbd6` (primary, 997), `de8d287` (50 retries), `7458e5d` (anchor).
- Corpus totals across all 4 completed 1,000-page batches: **4,000 attempted pages / 84 complete MAT editions** (`3,990` primary drafts, `10` failed raw outputs, `195` full-res retry candidates, `40` Agentic candidates). All `human_review: pending`, `training_eligible: false`; zero promotions.
