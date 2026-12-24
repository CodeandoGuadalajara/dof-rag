# Private Agentic second-opinion pilot — December 2026

Scope: 100 pages, not the archive. The operator reported 18,700/20,000 credits left, resetting January 18, 2027. Prior jobs reported 1,300 credits; do not subtract them again. No live account integration. The pilot reserves 10 credits per new PNG, up to 700 total. It does not authorize spending the rest, automatically renew, or disable paid billing at the provider. Reconfirm the provider rate, research sharing terms, remaining credits and that overage is disabled before submitting. New submissions stop early at 2027-01-17 00:00 UTC because the reset time zone is unknown.

`var/ocr-review-agentic-v1/ledger.sqlite` is a private, single-host SQLite queue. Do not delete, duplicate, share over a network drive, or reinitialize it to retry. `prepare` already ran. The index links scans and separate 4,096-token, full-resolution and Agentic outputs. Both local runs are Spark K3 C32, not Mac results. The 30 cached pages are the highest ranked eligible original-orientation pages; the other 70 are the matched holdout, including two rotated inputs. Ranking: digit disagreement +5, length gap over 20% +4, 100 or more table cells +2. Controls go last. Raw Markdown edit distances are not reference CER. Matching digit runs do not establish punctuation or table placement. Inspect the scans. No automatic replacement, promotion or training.

From `dof-rag/` on the Spark, use a private interactive terminal, not the agent chat. Only `submit` sends data. It sends one page at a time under a generic filename. After upload confirmation, the client reads `LLAMA_CLOUD_API_KEY` from `~/.config/dof-rag/llamaparse/.env` (owner-only, `chmod 600`). If the file is absent, it prompts for a temporary key using hidden input. Revoke temporary keys afterward. Do not store the key in the repo, shell history or a Rex monitoring command.

```sh
.venv/bin/python scripts/ocr_agentic_review.py status
.venv/bin/python scripts/ocr_agentic_review.py submit
.venv/bin/python scripts/ocr_agentic_review.py report
```

A reservation is committed before each POST. While `polling`, rerunning `submit` polls the saved job instead of posting it again. For `reserved` without a job ID, stop and reconcile with the dashboard; the upload may have succeeded. Unknown charges, price mismatches or invalid responses stop processing. Do not assume a failed request was free. `report` rebuilds the local review index after interruptions; both it and `submit` require the exclusive lock. `status` only reads accounting. The ledger estimates this pilot's usage, not other account activity. Reconcile with the dashboard before any subsequent pilot.
