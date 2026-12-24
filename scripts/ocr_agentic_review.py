"""Private DOF Agentic pilot. Only `submit` can contact the provider."""

import argparse
import fcntl
import getpass
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from rapidfuzz.distance import Levenshtein

VAR = Path(__file__).resolve().parents[1] / "var"
B = VAR / "ocr100-v1"
OUT = VAR / "ocr-review-agentic-v1"
URL = "https://api.cloud.llamaindex.ai/api/v2/parse"
# Stop early: exact reset time and provider time zone are unconfirmed.
CUTOFF = datetime(2027, 1, 17, tzinfo=timezone.utc)
PRICE = 10
LIMIT = 700


def load(path):
    return json.loads(path.read_bytes())


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Hash mismatch: {path}")
    return data


def hosted_text(data):
    job = data["job"]
    if (
        job["status"] != "COMPLETED"
        or job["tier"] != "agentic"
        or job["usage"]["credits"] != PRICE
    ):
        raise ValueError(
            "Unexpected status, tier or credit charge; reconcile before continuing"
        )
    (page,) = data["markdown"]["pages"]
    if page.get("success") is False or not page["markdown"].strip():
        raise ValueError("No usable Markdown")
    return "\n\n".join(page[k] for k in ("header", "markdown", "footer") if page.get(k))


def sources(key, cached):
    if cached:
        return B / "native-v12/cap4096" / key, B / "native-v10/k3-c32" / key
    return B / "native-v13/hold-cap4096" / key, B / "native-v11/hold-k3-c32" / key


def local_text(folder, digest):
    row = load(folder / "response.json")
    if row["input_sha256"] != digest or row["rejected"]:
        raise ValueError(f"Unmatched or rejected local response: {folder}")
    return checked(folder / "page.md", load(folder / "result.json")["md_sha"]).decode()


def digits(text):
    return re.findall(r"\d+", re.sub(r"<[^>\n]+>", " ", text))


def candidate(p, cached):
    key = p["id"]
    if not re.fullmatch(r"[A-Za-z0-9-]+", key):
        raise ValueError("Invalid page ID")
    low, full = sources(key, cached)
    row = load(low / "response.json")
    if cached:
        image = B / "images" / f"{key}.png"
    elif row["clockwise"] == 90:
        image = B / "native-v13" / f"{key}-cw90.png"
    else:
        image = B / "native-v1/holdout" / f"{key}.png"
    digest = row["input_sha256"]
    if not row["clockwise"] and digest != p["image_sha256"]:
        raise ValueError("Source mismatch")
    checked(image, digest)
    a, b = (local_text(folder, digest) for folder in (low, full))
    reasons = []
    if digits(a) != digits(b):
        reasons.append("numbers")
    if abs(len(a) - len(b)) > max(len(a), len(b)) * 0.20:
        reasons.append("length")
    if max(a.count("<td"), b.count("<td")) >= 100:
        reasons.append("table")
    score = sum({"numbers": 5, "length": 4, "table": 2}[r] for r in reasons)
    if cached:
        folder = B / "llamaparse/agentic" / key
        result = load(folder / "result.json")
        data = load(folder / "response.json")
        hosted_text(data)
        if (
            result["hash"] != digest
            or checked(folder / "page.md", result["md_sha"]).decode()
            != data["markdown"]["pages"][0]["markdown"]
        ):
            raise ValueError("Cache mismatch")
    return (
        key,
        str(image.relative_to(B)),
        digest,
        score,
        ",".join(reasons) or "control",
        "cached" if cached else "queued",
    )


def prepare(db):
    old = load(B / "pages.json")
    hold = load(B / "native-v1/holdout/pages.json")
    if len(hold) != 70 or {p["source_sha256"] for p in old} & {
        p["source_sha256"] for p in hold
    }:
        raise ValueError("Unexpected holdout")
    # Cache is valid only for the original orientation submitted in December.
    pool = [
        candidate(p, True)
        for p in old
        if not load(B / "native-v12/cap4096" / p["id"] / "response.json")["clockwise"]
    ]
    rows = sorted(pool, key=lambda r: (-r[3], r[0]))[:30] + [
        candidate(p, False) for p in hold
    ]
    if len(rows) != 100 or len({r[2] for r in rows}) != 100:
        raise ValueError("Invalid pilot size or duplicate image")
    initialize(db, rows)


def initialize(db, rows):
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE cycle(reset TEXT PRIMARY KEY, allowance INT, opening_balance INT, pilot_limit INT)"
        )
        db.execute("INSERT INTO cycle VALUES('2027-01-18',20000,18700,?)", (LIMIT,))
        db.execute("""CREATE TABLE queue(id TEXT PRIMARY KEY, image TEXT, digest TEXT UNIQUE,
            risk INT, reason TEXT, state TEXT, reserved INT DEFAULT 0, charged INT DEFAULT 0,
            job TEXT UNIQUE, submitted TEXT, response BLOB)""")
        db.executemany(
            "INSERT INTO queue(id,image,digest,risk,reason,state) VALUES(?,?,?,?,?,?)",
            rows,
        )


def status(db):
    cycle = db.execute("SELECT * FROM cycle").fetchone()
    summary = dict(db.execute("SELECT state,count(*) FROM queue GROUP BY state"))
    reserved, charged = db.execute(
        "SELECT sum(reserved),sum(charged) FROM queue"
    ).fetchone()
    print(f"Agentic | reset {cycle[0]} | {summary}", flush=True)
    print(
        f"Pilot: {charged} confirmed + {reserved} reserved / {cycle[3]} credits; "
        f"projected balance {cycle[2] - reserved - charged} (not live)",
        flush=True,
    )


def reserve(db, key, now):
    with db:
        db.execute("BEGIN IMMEDIATE")
        opening, limit = db.execute(
            "SELECT opening_balance,pilot_limit FROM cycle"
        ).fetchone()
        used = db.execute("SELECT sum(reserved+charged) FROM queue").fetchone()[0]
        if now >= CUTOFF or used + PRICE > min(opening, limit, LIMIT):
            raise RuntimeError("Pilot cap or cycle cutoff reached")
        if db.execute("SELECT 1 FROM queue WHERE reserved>0").fetchone():
            raise RuntimeError("Reconcile outstanding submission first")
        result = db.execute(
            "UPDATE queue SET state='reserved',reserved=?,submitted=? WHERE id=? AND state='queued'",
            (PRICE, now.isoformat(), key),
        )
        if result.rowcount != 1:
            raise RuntimeError("Not queued")


def process(db, session, row):
    key, image, digest, state, jid = row
    if state == "reserved":
        raise RuntimeError(
            f"{key}: unknown upload outcome; check provider, never blindly resubmit"
        )
    if state not in ("queued", "polling"):
        raise RuntimeError("Not an active job")
    if state == "queued":
        if not re.fullmatch(r"\d{8}-(MAT|VES)-p\d{4}", key):
            raise ValueError("Only holdout pages may be uploaded")
        expected = {f"native-v1/holdout/{key}.png", f"native-v13/{key}-cw90.png"}
        if image not in expected or (B / image).resolve() != B / image:
            raise ValueError("Unexpected upload path")
        raw = checked(B / image, digest)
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
    for _ in range(120):
        time.sleep(2)
        response = session.get(
            URL + "/" + jid,
            params={"expand": "markdown,usage,job_metadata"},
            timeout=(10, 45),
            allow_redirects=False,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Poll HTTP {response.status_code}; resume by job ID")
        data = response.json()
        job = data["job"]
        if job["id"] != jid:
            raise ValueError("Unexpected job ID")
        if job["status"] in ("PENDING", "RUNNING", "QUEUED", "IN_PROGRESS"):
            continue
        hosted_text(data)
        if session.headers["Authorization"].split()[-1].encode() in response.content:
            raise ValueError("Unexpected response")
        with db:
            db.execute(
                "UPDATE queue SET state='done',charged=?,reserved=0,response=? WHERE id=?",
                (PRICE, response.content, key),
            )
        return
    raise TimeoutError("Job still pending; resume without resubmission")


def report(db):
    lines = [
        "# Agentic review — no automatic replacement",
        "",
        "Digit runs are compared in order; disagreements are not error labels.",
        "",
        "|Page|Risk|Source|4K vs full edits|4K vs hosted|Full vs hosted|Digit agreement|",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for key, image, digest, reason, state, raw in db.execute(
        "SELECT id,image,digest,reason,state,response FROM queue ORDER BY risk DESC,id"
    ):
        cached = state == "cached"
        low, full = sources(key, cached)
        a, b = (local_text(folder, digest) for folder in (low, full))
        link = f"[{key}](../ocr100-v1/{image}) [4K](../ocr100-v1/{low.relative_to(B)}/page.md) [full](../ocr100-v1/{full.relative_to(B)}/page.md)"
        extra = "—|—|—"
        if cached or raw:
            c = hosted_text(
                load(B / "llamaparse/agentic" / key / "response.json")
                if cached
                else json.loads(raw)
            )
            path = OUT / f"{key}.md"
            if not path.exists():
                with path.open("x") as f:
                    f.write(c)
            if path.read_bytes() != c.encode():
                raise ValueError("Hosted copy changed")
            link += f" [Agentic]({key}.md)"
            agree = (
                "both"
                if digits(a) == digits(b) == digits(c)
                else "4K"
                if digits(a) == digits(c)
                else "full"
                if digits(b) == digits(c)
                else "neither"
            )
            extra = f"{Levenshtein.distance(a, c)}|{Levenshtein.distance(b, c)}|{agree}"
        lines.append(f"|{link}|{reason}|{state}|{Levenshtein.distance(a, b)}|{extra}|")
    tmp = OUT / "index.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT / "index.md")


def api_key():
    path = Path.home() / ".config/dof-rag/llamaparse/.env"
    if not path.exists():
        return getpass.getpass("Temporary LlamaCloud key (hidden): ").strip()
    info = path.lstat()
    if (
        path.is_symlink()
        or not path.is_file()
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise PermissionError(f"Use an owner-only regular file (chmod 600): {path}")
    from dotenv import dotenv_values

    return (
        dotenv_values(path, interpolate=False).get("LLAMA_CLOUD_API_KEY") or ""
    ).strip()


def submit(db):
    import requests

    if not sys.stdin.isatty():
        raise RuntimeError("Use an interactive terminal to confirm the upload")
    if (
        input(
            "Confirm sharing 70 public scans and 10 credits/page, paid overage disabled [yes]: "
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
        rows = db.execute("""SELECT id,image,digest,state,job FROM queue
            WHERE state NOT IN ('cached','done') ORDER BY reserved DESC,risk DESC,id""").fetchall()
        for row in rows:
            process(db, session, row)
            status(db)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "status", "report", "submit"))
    action = parser.parse_args().action
    os.umask(0o077)
    OUT.mkdir(mode=0o700, exist_ok=True)
    db = sqlite3.connect(OUT / "ledger.sqlite")
    try:
        if action == "status":
            return status(db)
        with (OUT / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if action == "prepare":
                prepare(db)
            status(db)
            if action == "submit":
                submit(db)
            report(db)
    finally:
        db.close()


if __name__ == "__main__":
    main()
