"""Reusable bounded LlamaParse Agentic review batch runner.

Only `submit` contacts the provider. `prepare`, `status`, and `report` are offline.
"""

import argparse
import fcntl
import json
import os
import re
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from scripts.ocr_agentic_review import (
    CUTOFF,
    PRICE,
    URL,
    api_key,
    checked,
    digits,
    hosted_text,
    load,
    local_text,
)
from scripts.ocr_phase1 import reconcile
from scripts.ocr_route import primary, route

TRANSIENT_HTTP = {429, 500, 502, 503, 504}


def initialize(db, rows, opening_balance, limit):
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE cycle(reset TEXT PRIMARY KEY, allowance INT, opening_balance INT, pilot_limit INT)"
        )
        db.execute(
            "INSERT INTO cycle VALUES('2027-01-18', 20000, ?, ?)",
            (opening_balance, limit),
        )
        db.execute(
            """CREATE TABLE queue(
                id TEXT PRIMARY KEY, image TEXT, digest TEXT UNIQUE,
                risk INT, reason TEXT, state TEXT,
                reserved INT DEFAULT 0, charged INT DEFAULT 0,
                job TEXT UNIQUE, submitted TEXT, response BLOB
            )"""
        )
        db.executemany(
            "INSERT INTO queue(id,image,digest,risk,reason,state) VALUES(?,?,?,?,?,?)",
            rows,
        )


def prepare(db, batch_dir, out, limit, opening_balance, exclude):
    batch_dir = batch_dir.resolve()
    base = batch_dir.parent
    images_root = (batch_dir / "images").resolve()
    plan_rows = load(batch_dir / "batch/plan.json")
    inputs = load(batch_dir / "inputs.json")
    primary_dir = batch_dir / "batch/primary"
    full_dir = batch_dir / "batch/full"
    exclude_set = set(exclude)

    holds = []
    excluded = []
    queued = []
    with tempfile.TemporaryDirectory() as empty_cache:
        cache_dir = Path(empty_cache)
        for item in plan_rows:
            res = route(item, primary_dir, full_dir, cache_dir)
            if res["state"] != "api-approval-required":
                continue
            key = res["id"]
            if not re.fullmatch(r"\d{8}-(MAT|VES)-p\d{4}", key):
                raise ValueError(f"Invalid page ID: {key}")
            holds.append(key)
            if key in exclude_set:
                excluded.append({"id": key, "reasons": res["reasons"]})
                continue
            inp = inputs[key]
            rel_image = inp["image"]
            img_path = (base / rel_image).resolve()
            if not img_path.is_relative_to(images_root):
                raise ValueError(f"Unexpected image path: {rel_image}")
            digest = inp["input_sha256"]
            if digest != res["digest"]:
                raise ValueError(f"Digest drift for {key}")
            raw = checked(img_path, digest)
            if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"Expected PNG for {key}")
            reason = ",".join(res["reasons"]) or res["level"]
            queued.append((key, rel_image, digest, res["priority"], reason, "queued"))

    missing_excludes = sorted(exclude_set - set(holds))
    if missing_excludes:
        raise ValueError(f"Excluded IDs not in hold set: {missing_excludes}")
    if len({r[2] for r in queued}) != len(queued):
        raise ValueError("Duplicate image digest in queue")
    if limit > opening_balance:
        raise ValueError(f"Limit {limit} exceeds opening balance {opening_balance}")
    if len(queued) * PRICE > limit:
        raise ValueError(
            f"Queued cost {len(queued) * PRICE} exceeds cap {limit} ({len(queued)} pages)"
        )
    queued.sort(key=lambda r: (-r[3], r[0]))
    initialize(db, queued, opening_balance, limit)
    manifest = {
        "batch": str(batch_dir),
        "price_per_page": PRICE,
        "limit": limit,
        "opening_balance": opening_balance,
        "total_holds": len(holds),
        "excluded": sorted(excluded, key=lambda r: r["id"]),
        "queued_count": len(queued),
        "queued": [r[0] for r in queued],
    }
    manifest_path = out / "manifest.json"
    with manifest_path.open("x") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    print(
        f"Prepared: {len(holds)} tightened holds, {len(excluded)} excluded, "
        f"{len(queued)} queued, cap {limit} credits",
        flush=True,
    )
    return manifest


def status(db):
    cycle = db.execute("SELECT * FROM cycle").fetchone()
    summary = dict(db.execute("SELECT state,count(*) FROM queue GROUP BY state"))
    reserved, charged = db.execute(
        "SELECT coalesce(sum(reserved),0), coalesce(sum(charged),0) FROM queue"
    ).fetchone()
    print(f"Agentic | reset {cycle[0]} | {summary}", flush=True)
    print(
        f"Batch: {charged} confirmed + {reserved} reserved / {cycle[3]} credits; "
        f"projected balance {cycle[2] - reserved - charged} (not live)",
        flush=True,
    )


def reserve(db, key, now):
    with db:
        db.execute("BEGIN IMMEDIATE")
        opening, limit = db.execute(
            "SELECT opening_balance,pilot_limit FROM cycle"
        ).fetchone()
        used = db.execute(
            "SELECT coalesce(sum(reserved+charged),0) FROM queue"
        ).fetchone()[0]
        if now >= CUTOFF or used + PRICE > min(opening, limit):
            raise RuntimeError("Batch cap or cycle cutoff reached")
        if db.execute("SELECT 1 FROM queue WHERE reserved>0").fetchone():
            raise RuntimeError("Reconcile outstanding submission first")
        result = db.execute(
            "UPDATE queue SET state='reserved',reserved=?,submitted=? WHERE id=? AND state='queued'",
            (PRICE, now.isoformat(), key),
        )
        if result.rowcount != 1:
            raise RuntimeError("Not queued")


def process(db, session, batch_dir, row):
    key, rel_image, digest, state, jid = row
    if state == "reserved":
        raise RuntimeError(
            f"{key}: unknown upload outcome; check provider, never blindly resubmit"
        )
    if state not in ("queued", "polling"):
        raise RuntimeError("Not an active job")
    base = batch_dir.resolve().parent
    images_root = (batch_dir.resolve() / "images").resolve()
    if state == "queued":
        if not re.fullmatch(r"\d{8}-(MAT|VES)-p\d{4}", key):
            raise ValueError(f"Invalid page ID: {key}")
        img_path = (base / rel_image).resolve()
        if not img_path.is_relative_to(images_root):
            raise ValueError(f"Unexpected upload path: {rel_image}")
        raw = checked(img_path, digest)
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Expected PNG")
        reserve(db, key, datetime.now(timezone.utc))
        response = session.post(
            URL + "/upload",
            files={"file": ("page.png", raw, "image/png")},
            data={
                "configuration": json.dumps({"tier": "agentic", "version": "latest"})
            },
            timeout=(10, 90),
            allow_redirects=False,
        )
        if response.status_code not in (200, 201, 202):
            raise RuntimeError(
                f"Upload HTTP {response.status_code}; reservation retained"
            )
        jid = response.json()["id"]
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", jid)
            or session.headers["Authorization"].split()[-1] in jid
        ):
            raise ValueError("Invalid job ID")
        with db:
            db.execute("UPDATE queue SET state='polling',job=? WHERE id=?", (jid, key))
    secret = session.headers["Authorization"].split()[-1]
    for _ in range(120):
        time.sleep(2)
        response = session.get(
            URL + "/" + jid,
            params={"expand": "markdown,usage,job_metadata"},
            timeout=(10, 45),
            allow_redirects=False,
        )
        if response.status_code in TRANSIENT_HTTP:
            time.sleep(5)
            continue
        if response.status_code != 200:
            raise RuntimeError(f"Poll HTTP {response.status_code}; resume by job ID")
        data = response.json()
        job = data["job"]
        if job["id"] != jid:
            raise ValueError("Unexpected job ID")
        if job["status"] in ("PENDING", "RUNNING", "QUEUED", "IN_PROGRESS"):
            continue
        hosted_text(data)
        if secret.encode() in response.content:
            raise ValueError("Unexpected response")
        with db:
            db.execute(
                "UPDATE queue SET state='done',charged=?,reserved=0,response=? WHERE id=?",
                (PRICE, response.content, key),
            )
        return
    raise TimeoutError("Job still pending; resume without resubmission")


def submit(db, batch_dir, assume_yes=False):
    import requests

    if not assume_yes:
        if not sys.stdin.isatty():
            raise RuntimeError("Pass --yes or use an interactive terminal to confirm")
        if (
            input(
                "Confirm sharing queued public scans and 10 credits/page, paid overage disabled [yes]: "
            )
            != "yes"
        ):
            return
    key = api_key()
    if not re.fullmatch(r"llx-[A-Za-z0-9_-]+", key):
        raise ValueError("Invalid key format")
    with requests.Session() as session:
        session.trust_env = False
        session.headers["Authorization"] = "Bearer " + key
        rows = db.execute(
            """SELECT id,image,digest,state,job FROM queue
            WHERE state != 'done' ORDER BY reserved DESC,risk DESC,id"""
        ).fetchall()
        for idx, row in enumerate(rows, 1):
            print(f"[{idx}/{len(rows)}] Submitting/polling {row[0]}", flush=True)
            process(db, session, batch_dir, row)
            status(db)


def report(db, batch_dir, out):
    batch_dir = batch_dir.resolve()
    primary_dir = batch_dir / "batch/primary"
    full_dir = batch_dir / "batch/full"
    cycle = db.execute("SELECT * FROM cycle").fetchone()
    reserved, charged = db.execute(
        "SELECT coalesce(sum(reserved),0), coalesce(sum(charged),0) FROM queue"
    ).fetchone()

    lines = [
        "# Bounded Agentic 3-way review — no automatic replacement",
        "",
        "Digit runs are compared in order; disagreements are not error labels.",
        "For primary-failed pages (`base=full`), `reconcile` compares `full` against `agentic`.",
        "",
        "|Page|Base|Risk|State|4K vs full|4K vs Agentic|Full vs Agentic|Digit agreement|Level|Counts|",
        "|---|---|---|---|---:|---:|---:|---|---|---|",
    ]
    agree_counts = Counter()
    level_counts = Counter()
    pages_summary = []

    for key, rel_image, digest, risk, reason, state, raw in db.execute(
        "SELECT id,image,digest,risk,reason,state,response FROM queue ORDER BY risk DESC,id"
    ):
        p_row = primary(primary_dir / key)
        spark_text = None if p_row["rejected"] else p_row["text"]
        f_path = full_dir / key / "response.json"
        full_text = None
        if f_path.is_file():
            f_row = load(f_path)
            if f_row["input_sha256"] != digest:
                raise ValueError(f"Unmatched retry digest: {key}")
            if not f_row["rejected"] and f_row["finish"] == "stop":
                full_text = local_text(full_dir / key, digest)

        scan_link = os.path.relpath(batch_dir.parent / rel_image, out)
        links = [f"[{key}]({scan_link})"]
        if spark_text is not None:
            links.append(
                f"[4K]({os.path.relpath(primary_dir / key / 'page.md', out)})"
            )
        if full_text is not None:
            links.append(f"[full]({os.path.relpath(full_dir / key / 'page.md', out)})")

        base_name = "spark" if spark_text is not None else "full"
        d_pf = (
            str(Levenshtein.distance(spark_text, full_text))
            if spark_text is not None and full_text is not None
            else "—"
        )
        d_pa = "—"
        d_fa = "—"
        agree = "pending"
        level = "pending"
        counts = {}

        if state == "done" and raw:
            agentic_text = hosted_text(json.loads(raw))
            md_path = out / f"{key}.md"
            if not md_path.exists():
                with md_path.open("x") as fh:
                    fh.write(agentic_text)
            if md_path.read_bytes() != agentic_text.encode():
                raise ValueError(f"Hosted copy changed: {md_path}")
            links.append(f"[Agentic]({key}.md)")
            if spark_text is not None:
                d_pa = str(Levenshtein.distance(spark_text, agentic_text))
            if full_text is not None:
                d_fa = str(Levenshtein.distance(full_text, agentic_text))

            c_digits = digits(agentic_text)
            if spark_text is not None and full_text is not None:
                a_digits, b_digits = digits(spark_text), digits(full_text)
                agree = (
                    "both"
                    if a_digits == b_digits == c_digits
                    else "4K"
                    if a_digits == c_digits
                    else "full"
                    if b_digits == c_digits
                    else "neither"
                )
                texts = {
                    "spark": spark_text,
                    "full": full_text,
                    "agentic": agentic_text,
                }
            elif full_text is not None:
                agree = "full" if digits(full_text) == c_digits else "neither"
                texts = {"spark": full_text, "agentic": agentic_text}
            else:
                agree = "4K" if digits(spark_text) == c_digits else "neither"
                texts = {"spark": spark_text, "agentic": agentic_text}

            level, raw_counts, _ = reconcile(texts)
            counts = dict(raw_counts)
            agree_counts[agree] += 1
            level_counts[level] += 1

        lines.append(
            f"|{' '.join(links)}|{base_name}|{reason}|{state}|{d_pf}|{d_pa}|{d_fa}|{agree}|{level}|{counts}|"
        )
        pages_summary.append(
            {
                "id": key,
                "base": base_name,
                "primary_rejected": spark_text is None,
                "has_full": full_text is not None,
                "risk": risk,
                "reason": reason,
                "state": state,
                "edits_4k_full": None if d_pf == "—" else int(d_pf),
                "edits_4k_agentic": None if d_pa == "—" else int(d_pa),
                "edits_full_agentic": None if d_fa == "—" else int(d_fa),
                "digit_agreement": agree,
                "reconcile_level": level,
                "reconcile_counts": counts,
            }
        )

    idx_tmp = out / "index.tmp"
    idx_tmp.write_text("\n".join(lines) + "\n")
    idx_tmp.replace(out / "index.md")

    summary = {
        "batch": str(batch_dir),
        "reset": cycle[0],
        "opening_balance": cycle[2],
        "pilot_limit": cycle[3],
        "charged": charged,
        "reserved": reserved,
        "projected_balance": cycle[2] - reserved - charged,
        "states": dict(Counter(p["state"] for p in pages_summary)),
        "digit_agreement": dict(agree_counts),
        "reconcile_levels": dict(level_counts),
        "pages": pages_summary,
    }
    sum_tmp = out / "summary.tmp"
    sum_tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    sum_tmp.replace(out / "summary.json")
    print(
        f"Report written: {len(pages_summary)} pages, charged={charged}, "
        f"reserved={reserved}, agreement={dict(agree_counts)}, levels={dict(level_counts)}",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "status", "submit", "report"))
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--opening-balance", type=int, default=18000)
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    os.umask(0o077)
    out = args.out.resolve()
    out.mkdir(mode=0o700, exist_ok=True)
    ledger = out / "ledger.sqlite"
    if args.action == "prepare" and ledger.exists():
        raise FileExistsError(f"Refusing to overwrite existing ledger: {ledger}")
    db = sqlite3.connect(ledger)
    try:
        if args.action == "status":
            return status(db)
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == "prepare":
                prepare(
                    db,
                    args.batch,
                    out,
                    args.limit,
                    args.opening_balance,
                    args.exclude,
                )
            elif args.action == "submit":
                status(db)
                submit(db, args.batch, assume_yes=args.yes)
            elif args.action == "report":
                report(db, args.batch, out)
    finally:
        db.close()


if __name__ == "__main__":
    main()
