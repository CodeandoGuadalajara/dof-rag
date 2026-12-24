# DOF OCR corpus project

Consolidated 2026-11-26 from the three 2026-11-18 handover docs, which were removed.
Current status is in `AGENTS.md`; this file holds decisions, design and operating
instructions. Recheck live state before acting on any status claim.

## Goal and decisions

- Download historical DOF PDFs, OCR them, keep Markdown in a **separate Git repo**
  (`../dof-ocr-corpus`, branch `main`, no remote, no publication approved).
- Preserve original extraction bytes in Git history; human corrections go in later
  commits. Never squash, never overwrite corrected text with a model rerun.
  Rerun = new attempt directory + explicit promotion after comparison.
- Keep source PDFs; regenerate page images on demand with recorded renderer
  args/version and image hash. PDFs/images/SQLite stay outside Git.
- Fine-tuning a selected open model is future work, not authorized. Requires
  fully reviewed page/crop targets and evaluation split by PDF edition. Isolated
  GPU only.
- Current priority is the first high-quality transcription of scanned pages
  from 1930 through 1999. Preserve reading order, tables and illustrations.
  The downloader enumerates MAT/VES filenames. Additional editions outside
  this pattern still require discovery against official listings.
- User values extraction quality over expanding the editor UI.

## Native OCRia and Mac handoff (2026-12-22, 13:26 CST)

[Portable results, provenance, quality findings and M3 pilot instructions](ocr-spark-m3-2026-12-22.md).
The local kit `var/ocr100-v1/dof-m3-pilot-v1.zip` contains the notes, 16 hashed
inputs, prompt and a loopback-only serial client, **not** weights or services.
Mac performance is unmeasured. Keep the kit private and out of Git.

The 100-page Spark MLP FP8 K1 C24 run took 7.82 s/page (3.894% normalized
CER on 48 references); K2 C24 took 7.06 (4.001%) and K3 C24 6.84 (3.965%).
These supersede the older Q8 throughput recommendation, not the need for
visual review. K1 C32 was not complete at this checkpoint. Check `native-v9/` and user unit
`dof-ocria-native-v9` before further GPU work. No corpus promotion.

The [M3 Pro 36 GB Metal/MLX pilot](ocr-m3-2026-12-23.md) completed on 23
December. Best measured AC throughput was MLX 4-bit continuous C4 without a
draft model: 63.44 s/page (56.75 pages/hour), 8.650% CER on the same 16-page
subset. MLX 4-bit serial MTP K1 scored 8.556% at 72.32 s/page but had a large
transient GPU-memory allocation. The Mac does not meet its 194 pages/hour target;
use C4 only for a further frozen-100 evaluation, with orientation preprocessing
and independent review as additional roles. No archive assignment or promotion.

## Orientation screening (2026-12-21, Mexico City)

`var/ocr100-v1/orientation-v1/`: `audit.py` uses the pinned Pleias CPU page
classifier on each frozen PNG at four angles; `audit.json` retains all votes.
The cached CPU pipeline (page + line checks) matched the provisional dominant
body direction on 99/100, missing 31081995-MAT p208. Page-only 3-of-4 voting
caught that page but missed one inverted page and abstained twice (97 matches).
`prepare.py` retained the cached nonzero corrections; otherwise it accepts a
sideways majority only if the original page vote agrees. This selected three
clockwise 90° turns and two 180° turns, leaving 95 unchanged including the sparse
1942 page with a vertical margin. **In-sample diagnostic**: the rule was chosen
after inspecting these scans, not independently validated. Four views are not
four independent pages. 13.14 s for 400 page predictions includes image reads,
not the earlier CPU line checks. Do not use as an archive throughput estimate.

`inputs/manifest.json` contains fresh PNG hashes and clockwise transforms;
`tables/` is the reused serial Q8 harness output for five original/corrected
pairs and five untouched controls, not the earlier C16 arm. `review.py` checks
selected terms and repeated values, not semantic accuracy or table placement.
Only the tariff page in the rotated subset has a provisional text reference.

All 15 serial requests completed (588.54 s). `orientation-v1/README.md` has
per-pair findings. Selected string presence rose from 37/46 to 46/46; 5/5
unchanged controls were byte-identical to prior serial Q8. The tariff pair
reproduced the previous results exactly. Rotation fixed four financial separators
on 1995 p208 and header duplication on 1997 p209 but introduced errors, including
MONTIEL → MONTEL on 1999 p308. Never treat term presence as page acceptance.
The targeted `review.py` checks also flag the 1967 grand-total mismatch (90,000)
and 1975 unit substitution. Next test the frozen rule on unseen editions with
manual direction labels, names, financial fields and mixed-orientation controls
before any archive-scale routing.

## Q8 C16 and tariff orientation review (2026-12-19)

Both experiments finished; restoration and live model/web/scheduler checks passed.
See `var/ocr100-v1/ocria-c16-100-v1/review.md` for the 12 cell checks and
scan findings. C16 is the offline throughput candidate: 18.75 vs C8 19.74 s/page,
but 272.54 vs 149.08 s mean individual latency. CER v2 4.242% vs 4.293%; one
tariff page accounts for 109/111 fewer edits and all net identifier/cell losses.
Do not claim general accuracy improvement. The 1967 amount remains wrong.

On the separate serial 1999-p48 test, 90° clockwise rotation recovered 12/12
selected amounts in the correct positions vs 0/12 unrotated despite 7/12 values
present. Manual crops recovered 11/12 in position, 9/12 requiring exact plan
spelling. One page only. Next: test orientation detection/correction on a larger
stratified sample with upright controls. Keep original image, transform and result
separate; escalate residual grid failures to crops and financial checks.

## Full Q8 C8 validation and visual review (2026-12-19)

All 100 image hashes checked and C8 responses stopped normally. Automatic
restoration recorded and live health/services verified. `var/ocr100-v1/ocria-c8-100-v1/`:
`c8/metrics.json` (scores and flags), `review/index.html` (19 normalized text
changes with scan links). Raw Markdown changed on 29/100 pages. Raw outputs
and provisional references preserved; no promotion. The 16-page and full C8
runs differed after normalization on 1930-p13 and 1999-p48 in their shared
subset. Do not assume deterministic results across different batches.

- 19.74 wall seconds/page (2.43× serial throughput, 182.3 pages/hour), 149.08 s
  mean individual request latency. Minimum sampled available memory 87.17 GiB.
- CER v2 on the 48 provisional references only: serial 4.256%, C8 4.293%
  (prose 0.460→0.451%, difficult 7.590→7.668%). 1999-p48 alone accounts for
  76 of 80 net extra edits and **all** net identifier (+2) and cell (+5) gains.
  These presence scores do not establish correct table placement.
- Reviewed all four numeric flags against scans; both table flags overlap them.
  1930-p13: C8 corrects the printed subtotal to 1.112,478.64 from 1.112,473.64.
  18021941-MAT-p0005: (11-37) → (R-37); ink obscures the notice code, do not
  certify. Both say “81 enero”, a separate invalid date. Neither this page nor
  the 1967 one has a scored reference.
- 03061967-MAT-p0023: C8 drops empty cells (four to three in seven rows).
  Serial 362,821 and C8 262,821 both fail reconciliation. The four reserves
  add to 1,889,075; 28,810,487 − 16,000,000 − 10,058,591 − 1,889,075 =
  862,821, also LightOn's reading. The glyph is blurred; retain as a proposed
  reading, not a silent correction. Both OCRia totals also need review.
- 1999-p48: C8 recovered several prices but dropped $301, $820 and $247,
  shuffled plan headers and copied analog minute bands into digital tables.
  Both outputs need table reconstruction. 02011975-MAT-p0041 shows a blind
  spot of numeric checks: printed 6/9 pas. (passengers) became ptas. (doors).

Use C8 as a **draft speed baseline**, not an accepted corpus extractor. Before
scaling, test rotation and individual table crops, reconciliation and unit checks,
with reviewed cell-to-header associations. For speed, compare C16 on the same
100 before changing runtimes. The OCR vLLM environment is 0.22.1, below the
publisher's 0.30 minimum; use a separate compatible environment, not an in-place
upgrade. No new GPU run or archive processing is implied by this review.

## Q8 batching quality review (2026-12-19, Mexico City)

`var/ocr100-v1/ocria-batch-v1/`: 16 matched pages (8 prose, 8 difficult,
69,078 reference characters). All 80 responses stopped normally and matched
saved Markdown and hashes. Restoration record and live chat, scheduler, web,
GPU and loopback checks passed. The pilot below supersedes the proposed
concurrency test further down. Do not compare its CER to the 48-page score.

| Arm | Wall s/page | CER v2 | Cells present /496 | Normalized pages identical to serial /16 |
| --- | ---: | ---: | ---: | ---: |
| Serial | 47.43 | 9.499% | 447 | 16 |
| 2 concurrent | 31.85 | 9.468% | 445 | 14 |
| 4 concurrent | 23.90 | 9.468% | 445 | 14 |
| 8 concurrent | 22.71 | 9.469% | 445 | 15 |
| Serial ngram-mod | 47.70 | 9.499% | 447 | 16 |

All arms: prose CER 0.687%, identifiers 227/245 and anchor strings 95/108.
N-gram accepted 773/4,800 proposals without speeding up. Matched v2 scores
from `review-v2/partial.json`: LightOn 8.215%, 238 identifiers, 462 cells;
Agentic 7.790%, 232 identifiers, 452 cells. Presence is not placement.

Compared every changed output. On 1999-p48 all concurrent arms give the same
broken tariff grid. Relative to serial they gain $971 and $1,187 but lose
$0.98, $0.80, $247 and $507 (confirmed on rotated scan). Their 21 fewer
character edits on this page do not mean safer tables. C4 alone correctly
reads the final digits 478.64 instead of 473.64 on 1930-p13. C2 changes
bond table structure and 13177 to 1317 on 1940-p23; scan is too degraded to
certify the number. Other differences are formatting/whitespace only. The
1960-p07 reference-order issue alone contributes 2,762 serial edits.

Next: validate C8 on the full frozen 100; explicitly review multi-table pages,
rotated scans and changed amounts before promotion. No archive run authorized.

## Full OCRia-1 follow-up (2026-12-19, Mexico City)

This is the 4B model, not Nano. `var/ocr100-v1/ocria-full-v1/` pins GGUF
95798d024f7142f49de8ac9806cf7610b1d41c75, prompt and F16 projector. Initial
llama.cpp 69f201a failed to load the fused SSM tensor; restoration verified.
`ocria-full-r2/` uses the existing NariQ llama.cpp build 9d5c990, single slot,
32K, 300 DPI, greedy, thinking off. User cancelled BF16 at 81 saved responses
on Dec 19 at 00:08 CST via parent `dof-ocria-full-r2`. CPU skipped by request;
no CPU model loaded. Preserve the interrupted page separately from saved results.

From `dof-rag/`, `.venv/bin/python var/ocr100-v1/score_v2.py` scores all ten
configurations offline. Same 48 provisional references (217,416 characters).
In addition to the original rules, strip standalone Markdown fences, page_header,
page_footer, page_number and hr tags; retain their contents and numerical punctuation.
The old scorer and scores are untouched. `review-v2/partial.json` contains
all saved results; no `summary.json` is expected because BF16 was cancelled.
The full-coverage scoring waiter was stopped.

| Model | Prose CER v2 | Difficult CER v2 | Combined CER v2 |
| --- | ---: | ---: | ---: |
| Agentic | 0.428% | 6.792% | 3.816% |
| LightOn | 0.382% | 6.847% | 3.824% |
| OCRia Q8 | 0.460% | 7.590% | 4.256% |
| OCRia BF16 | 0.452% | 7.960% | 4.449% |

Q8 returned 100/100 nonempty, normal stops at 47.87 s mean. BF16 had all
48 scored pages by page 73; its 84.8 s mean covers only the 81 saved responses.
Original Q8/BF16 CER 6.195%/6.385%. Q8 recovered 520/562 identifiers and
1,209/1,291 cell strings. Presence is not position. Q8 had fewer edits than
LightOn on 18 pages, tied on 2, more on 28. Two pages contributed +1,015
of the net +940 edits. Do not remove them from the comparison.

### Visual spot checks and next experiment

Open `var/ocr100-v1/review-v2/index.html` locally (regenerate with `build.py`
in that directory). All 100 scans and four model texts, 19 layout flags first.
Five targeted spot checks, not full-page certification:

- 1950-p01-expanded-difficult: Q8 interleaves the two SUMARIO columns,
  inserting the agrarian department between Treasury items (+447 edits vs LightOn).
- 1999-p48-difficult: the sideways tariff sheet has two separate analog tables.
  Q8 merges them (+568 edits); BF16 repeats empty cells and hits 32,768 tokens
  after 942.8 s. LightOn and Agentic separate them, but Agentic reads page 49 for 48.
- 1960-p07-difficult: the lower-left agenda continues VIII to IX at top right.
  All three preserve this; the provisional reference puts IX before VIII. Flag
  for independent correction in a new reference version, not a score override.
- 1930-p13-expanded-difficult: Q8 offsets the 203,644.54 subtotal from the two
  Caja amounts as printed; LightOn collapses the first three amounts into one column.
- 31081995-MAT-p0208: the rotated scan prints 400,000.00 and 700,000.00.
  Q8 substitutes 400.000.00 and 700.000.00; LightOn and Agentic retain commas.

Q8 server timing means: 9.05 s prompt, 38.53 s decode (~80% of elapsed).
Even zero prompt cost would not meet 5 s/page. Next isolated pilot: compare
one vs two then four concurrent page requests, 32K per slot, same pinned Q8,
image limits and prompt, measure wall time per accepted page and memory. Test
ngram speculation separately (runtime supports ngram-mod; no MTP weights).
Keep a serial control, stop on truncation/loops or material numeric/layout
regressions. No speedup established. Do not overlap production or other trials.

## 100-page model benchmark complete (2026-12-18 20:20 CST)

All requested arms processed the same 100 frozen, source-hash-verified 300-DPI
PNGs. No benchmark remains active. The original GPU run and separate Pleias GPU
run restored TensorFold successfully; scheduler and web are active. Recheck
live health before any new GPU work. Detailed protocol and failed-setup history:
`docs/ocr100-2026-12-18.md`.

### Inputs, models and artifacts

- `var/ocr100-v1/pages.json`: source PDF/page, source SHA-256, image SHA-256 and
  reference SHA-256. `images/`: frozen PNGs. `sheet.jpg`: contact sheet.
- The 48 November historical pages have provisional references (18 prose and
  30 difficult). The other 52 pages add seven-decade coverage and deliberately
  difficult seal, sideways, partial and inverted pages; they have no text score.
- `lock.json` pins LightOnOCR-3-4B `b71010f095dc3735de7ee6b9969bff8f8f50b39a`,
  PaddleOCR-VL 1.8 `7ce6ff8e4aac449e61f6086641912161b09216ae`, GLM-OCR
  `2e85a62840ccac27daa451df36c736c4636b8628`, and PP-DocLayout V4/V3.
- Pleias uses official engine commit
  `14d2246283489bc55b9052fcc2af0586057f93a9`, core model
  `c156e83be3c54dd39a61e2645a4c7bdc9a6da2c3`, and 21 verified ONNX files.
  See `pleias-v1/model-lock.json`, `requirements.freeze.txt` and `parity.json`.
  Its successful GPU lifecycle is `pleias-v1/gpu-r2`; preserve failed r1/setup.
- OCRia Nano runs locally through LiteParse 2.26.0 on CPU. Its custom model
  license has revenue/funding and competing-service restrictions; review before
  production or using outputs for training. Pleias code/weights are MIT.
- LlamaParse used Cost Effective and Agentic with `version=latest`, no custom
  prompt, on identical PNGs. Raw responses, usage, Markdown, structured layout
  and separately returned headers/footers are saved under `llamaparse/`.
  The service returned no exact model revision. The two tiers consumed 300 and
  1,000 credits respectively. Never commit the temporary API key.

### Results

The table uses `var/ocr100-v1/hosted_report.py`: Unicode NFC, collapsed
whitespace, removed figure links and common table/heading markup, then aggregate
character edit distance. Local times are means including precomputed layout
where applicable; hosted times are medians including upload/polling with up to
three concurrent jobs. Pleias GPU time is batch time divided by pages in each
batch. These are not perfectly comparable throughput measurements.

| Model | Pages | Time/page | Prose CER | Difficult CER | Combined CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightOnOCR 3-4B grounding GPU | 100 | 126.83 s | 0.38% | 6.85% | 3.824% |
| LlamaParse Agentic | 100 | 4.70 s median | 0.43% | 6.79% | 3.816% |
| LlamaParse Cost Effective | 100 | 4.70 s median | 1.06% | 8.99% | 5.281% |
| GLM-OCR GPU | 100 | 21.87 s | 2.63% | 19.27% | 11.487% |
| Pleias GPU | 100 | 0.417 s amortized | 8.61% | 26.96% | 18.38% |
| Pleias CPU | 100 | 0.927 s | 8.58% | 26.13% | 17.93% |
| OCRia Nano 1.5 CPU | 100 | 1.062 s | 20.92% | 17.87% | 19.29% |
| PaddleOCR-VL 1.8 GPU | 100 | 14.84 s | 11.12% | 34.93% | 23.801% |

LightOn has the most exact identifier and table-cell-string matches (535/562
and 1,221/1,291). Agentic has 523/562 and 1,206/1,291. These are substring
checks, not proof of correct row/column placement or reading order. All arms
returned text on every page, but completeness and visual structure still need
review. The earlier plain-transcription scorer produced different values;
do not mix those CERs with this table.

Pleias is the local speed leader but not a quality candidate for the default
first pass. Only 29/100 Pleias CPU/GPU Markdown files are byte-identical, with
28,063 aggregate character edits; hardware parity is not established. Nano is
fast but also trails LightOn/Agentic in accuracy. Paddle's custom Transformers
pipeline omitted SDK geometric rectification and cross-page reconstruction;
this is not the vendor's full SDK speed/quality ceiling.

### Review and reproduce locally

- Full metrics: `var/ocr100-v1/llamaparse/summary.json`.
- Hosted side-by-side review: `var/ocr100-v1/llamaparse/README.md`.
- Raw local outputs: `cuda-cached/{paddle,light,glm}`, `pleias-v1/{gpu,cpu}`,
  `nano-v1`. Layout disagreement candidates: `table-disagreements.json`.
- From `dof-rag/`, scoring only (no uploads or charges):

```bash
.venv/bin/python var/ocr100-v1/hosted_report.py
.venv/bin/python var/ocr100-v1/report.py
.venv/bin/python var/ocr100-v1/compare_text.py
```

Do not run `var/ocr100-v1/cloud.py` again: it submits paid hosted jobs.
No benchmark output has been promoted automatically into `../dof-ocr-corpus`.

## Archive inventory checkpoint (2026-12-18, Mexico City)

Download and CPU classification are complete: 19,833 PDFs, 1,043,777 pages,
216,278,393,099 bytes, zero pending or failed downloads. Reconcile 31,301
non-PDF responses and extra editions separately. All inventory records passed
receipt and page checks after recovery.

- `scripts/ocr_tile_audit.py` measures the union of PDFium image bounds
  clipped to the page. Overlapping strips count once. This is a heuristic.
  Of 284,914 uncertain pages, 284,911 met the 65% threshold.
- `scripts/ocr_first_pass_queue.py` built `var/ocr-first-pass-v1/queue.sqlite`.
  Original routes: 1,043,492 OCR candidates, 266 digital-like pages for review,
  16 held pages (03031963-MAT duplicates June 3), and three low-coverage pages.
  Visual inspection adds those three to OCR: 03121996-MAT p53 and
  30011997-MAT pp195,209. Total 1,043,495 OCR candidates before checking
  existing corpus pages.
- Local corpus commits 03fe0f6 and 7b08265 preserve direct visual ChatGPT
  transcriptions and anchors for 31081995-MAT pp1,208. Human review pending.
  PDF page 208 is printed page 112, section two; body reads clockwise 90°.
- Older pilot metrics and failed guarded attempts are retained as history.
  Do not use the old 27–45 s/page Ovis timings to budget the new candidates.

## Historical download (2026-12-15 22:46:58 CST, Mexico City)

The user service `dof-descarga-1930-1999` was active at this checkpoint.
It started at 19:11 CST and interleaves years by month and day. All 70 years
have at least one PDF. The 23.5% figure measures candidates attempted
(12,006 of 51,134). Actual edition and page coverage remains unknown.

| Inventory status | Candidates | Details |
| --- | ---: | --- |
| downloaded | 4,637 | 228,842 pages, 46,192,633,401 bytes (46.19 GB) |
| non_pdf_response | 7,344 | Requires reconciliation before declaring an edition absent |
| error | 25 | All were DNS resolution failures at this checkpoint |
| pending | 39,128 | Awaiting first attempt |

### Monitor and resume

Run from `dof-rag/`. Inventory timestamps are UTC. Check the journal and
inventory together since an inactive transient unit alone cannot prove completion.

```bash
systemctl --user is-active dof-descarga-1930-1999
journalctl --user -u dof-descarga-1930-1999 -n 20 --no-pager
python3 - <<'PY'
import sqlite3
db = sqlite3.connect('file:var/ocr-download-1930-1999.sqlite?mode=ro', uri=True)
for row in db.execute('SELECT status, COUNT(*), SUM(pages), SUM(bytes), MAX(completed_at) FROM downloads GROUP BY status'):
    print(row)
PY
```

The local wrapper `var/dof-1930-1999/descarga.py` sets the historical years
and uses a separate inventory and lock. It runs sequentially in batches of 100,
with a 100 GiB free-space reserve. It stops if at least 20 of the latest 100
attempted candidates have errors. Inspect failures and partial files first.
Only if the unit has stopped, pending rows remain and the cause is resolved,
resume from the same database with the original limits.

```bash
systemd-run --user --unit=dof-descarga-1930-1999 --working-directory="$PWD" \
  -p MemoryMax=2G -p CPUQuota=100% -p Nice=10 \
  "$PWD/.venv/bin/python" "$PWD/var/dof-1930-1999/descarga.py"
```

The wrapper exits when pending rows are exhausted. Check errors separately.
For a bounded retry after the unit stops and pending reaches zero, use
`.venv/bin/python -m scripts.download_ocr_archive run --db var/ocr-download-1930-1999.sqlite --limit 100`.
It selects errors below three attempts. Non-PDF responses require separate
investigation. Never initialize this historical DB with the default year list.

### Eight-edition sample (separate from download counts)

The 312 pages from `dof-ocr-sample/` are provisional. Under
`var/dof-1930-1999/`, open `LECTURA.md` for page links, `REVISION.md` for 41
flagged pages, `pages.json` for source and image hashes, or `DOF-muestra.zip`
for the verified bundle. Each page includes a full facsimile. Individual
illustrations still need extraction.

Tesseract 5.3.4 Spanish ran on CPU for all 312 pages. The displayed drafts
use embedded text for 206 pages, Tesseract for 58 and prior OvisOCR3 results
for 48 (45 plain text, three native Markdown). Flags cover short text, HTML
tables and low word overlap. Overlap ignores order and cannot establish
accuracy. Keep embedded text as a comparison aid only. No sample page was
promoted by this pass.

## Earlier archive and corpus baseline (2026-11-26)

- Downloads finished: 3,239 PDFs / 521,762 pages / ~18 GB in `../dof-pdf-archive/`.
  3,971 non-PDF HTTP-200 responses (likely absent editions, NOT proven) and 10
  errors remain unreconciled in the inventory.
- Classification: only 12 PDFs done. Old ones scan-like; recent ones digital-like
  with matching Word files (coverage unverified).
- Extraction: one page (`26051920-MAT` p1) committed (`9688cc7` + anchor commit),
  unreviewed, training-ineligible. Resume verified.
- Bounded chat+OCR coexistence test passed (short synthetic chat only). Long
  context, multi-user and unattended bulk coexistence are NOT qualified.

## Layout and paths

- App repo `dof-rag/` (scripts below, all uncommitted). Corpus repo `../dof-ocr-corpus`:
  - `pages/<year>/<edition-id>/p0001.md` — extracted Markdown (HTML tables allowed).
  - `provenance/<year>/<edition-id>/source.json` — download receipts (untracked).
  - `provenance/.../pNNNN.json` + `extractions/.../pNNNN.json` — per-page
    provenance and extraction-commit anchor (a file can't contain its own hash,
    so the anchor is a second commit).
- Both inventories use `../dof-pdf-archive/`. The earlier DB
  `var/ocr-download-2026-11-18.sqlite` covers 1920–1924 and 2022 through
  2026-11-18 only (7,220 candidates, pre-TLS-fix snapshot kept).
  The 1930–1999 DB is `var/ocr-download-1930-1999.sqlite`.
- PDF classifier output: `var/ocr-inventory-v1/`.
- Existing Word corpus `../dof_md` (~63 GB) is NOT imported into the corpus repo.
- Earlier benchmark/review data: `var/ocr-benchmark/`; December 100-page inputs,
  outputs, hosted responses and metrics: `var/ocr100-v1/`.

## Tools

- `scripts/download_ocr_archive.py` — resumable sequential downloader. DOF needs
  the legacy TLS context (`DEFAULT@SECLEVEL=1`, host-specific, cert verification
  ON). Lock prevents concurrent runs; partial files refused, never overwritten.
- `scripts/classify_ocr_archive.py` — CPU-only per-PDF page inventory: text/image
  evidence, scan/digital/mixed heuristics, Word-file presence. Heuristics are not
  ground truth; hidden OCR text is untrusted; Word presence ≠ verified coverage.
  `--limit N [--year YYYY]`, resumes by content-addressed output files.
- `scripts/ocr_corpus.py prepare --edition DDMMYYYY-MAT --page N --destination DIR`
  — validate source against receipt, render page (pdftoppm 150dpi PNG), write plan
  with model pin, prompt, settings, hashes. Repeat = resume; partial dir refused.
- `scripts/test_ocr_coexistence.py --destination DIR` — the ONLY approved way to
  run Ovis alongside production chat: single-page, 1 GiB KV, guards (≥32 GiB start,
  stop at <20 GiB available / +512 MiB swap / chat health or latency failure),
  10-min systemd limit. Or use an isolated window instead. No production config changes.
- `scripts/ocr_corpus.py promote --destination DIR` — after output review:
  format-validates, refuses existing pages/provenance/staged user changes, commits
  exact paths only, then anchor commit. Candidates stay `human_review=pending`,
  `training_eligible=false`. On Git failure inspect manually; never auto-reset.
- `scripts/run_native_table_pilot.py` + `native_table_pilot_lifecycle.py` — isolated
  pilot runner with stop-post production restore (systemd unit required).
  `resume_completed` skips saved outputs without loading the model.

## Model and quality findings

- **No production extractor has been selected.** The December benchmark
  supersedes the earlier tentative OvisOCR3 choice. LightOn grounding is the
  local text-quality leader; hosted Agentic is essentially tied on combined CER
  and is much faster per request. Cost Effective is cheaper but less accurate.
- Local LightOn throughput is not yet suitable for a million-page serial run.
  Benchmark an optimized/batched serving path before committing. Pleias and
  Nano are fast enough for high-volume processing but did not meet the accuracy
  of LightOn/Agentic on this difficult historical sample.
- Format validity ≠ accuracy: known table cell misplacements remain (e.g.
  Oro/Plata columns on 1930-p13), plus possible span/coverage errors and
  truncation. Review facsimiles before trusting outputs. Model agreement is
  also not proof of correctness.
- Preserve HTML tables where needed. Link original figure crops to source pages;
  a generated image description is not a replacement for the source figure.
- Kimi reference transcriptions and review proposals are provisional, not
  infallible ground truth. Human corrections must remain separate Git commits.
- Hosted GLM-OCR and Mistral remain unevaluated. Earlier GLM hosted cost was only
  a token-based estimate (~$400/archive), not a measured quote. LlamaParse list-
  price projections were ~$3,913 (Cost Effective) and ~$13,044 (Agentic) for
  1,043,495 pages before credits, taxes, retries or discounts.

## Human review

- Admin UI `/admin/ocr` (auth + CSRF) exists; 12-page Kimi review pilot done.
- **Preserve** `var/ocr-benchmark/human-review/web-decisions.json` and the user's
  correction `ovisocr3:1960-p02-expanded-prose`. Do not rewrite legacy review data.

## Next steps for a new session

1. **Review before choosing.** Reconcile the latest native MTP trials and
   [Mac pilot](ocr-spark-m3-2026-12-22.md) first. Build a cross-model page comparison for LightOn,
   Agentic and Cost Effective; inspect the 19 layout-count disagreements, all
   truncated/empty outputs, numeric identifiers and table cell placement. Use
   the original PNG, not another model's output, as the visual authority.
2. **Close quality gaps.** Verify reading order, omitted blocks, rotated pages,
   figure crops and table structure separately from CER. Improve the 48
   provisional references where visual review finds reference errors; preserve
   scoring versions so old and new numbers remain distinguishable.
3. **Choose and budget a pipeline.** Compare LightOn local batching/optimized
   serving against a primary-plus-reviewer hosted strategy. Hosted GLM-OCR and
   Mistral pilots require credentials and explicit spend approval. Do not send
   the archive or start bulk paid processing from this handoff alone.
4. **Run one bounded corpus batch.** After selecting the extractor, use the
   existing queue and `ocr_corpus.py` provenance/promotion workflow. Preserve
   raw model output, exact model revision, renderer and prompt. Keep candidates
   `human_review=pending`, `training_eligible=false`; never overwrite human edits.
5. **Scale only after acceptance.** Measure seconds per accepted page, retries,
   memory and power on a representative batch. Use an approved isolated GPU
   window with automatic production restoration for local bulk inference.
   Reconcile official-listing gaps and extra editions independently of OCR.
6. **Training remains later work.** Only reviewed corrections can become training
   targets. Use edition-level holdouts and obtain separate training approval.
