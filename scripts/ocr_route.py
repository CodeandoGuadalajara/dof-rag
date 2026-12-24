"""Plan bounded full-resolution retries, then route disagreements to cached Agentic or a hold queue."""

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from scripts.ocr_phase1 import CRITICAL, inspect, pilot, plain, reconcile, save, sha256
from scripts.ocr_pleias_cpu import CODE, MODEL


def risk(row):
    text = row["text"]
    if row["rejected"] or row["finish"] != "stop" or not text.strip():
        return 5, ["failed"]
    issues, _, _, _, _ = inspect(text)
    flags = sorted({kind for kind, _ in issues})
    if re.search(r"\d[?\ufffd]\d|\d+[,.]\d*\ufffd", plain(text)):
        flags.append("uncertain-number")
    if (
        text.count("<td") >= 200
        or len(pilot.digits(text)) >= 300
        or len(plain(text)) >= 8500
    ):
        flags.append("dense")
    if set(flags) & (CRITICAL | {"uncertain-number"}):
        return 4, flags
    if "table" in flags:
        return 3, flags
    if "dense" in flags:
        return 2, flags
    return int(bool(flags)), flags


def primary(folder):
    row = pilot.load(folder / "response.json")
    digest = row["input_sha256"]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid image hash")
    if not row["rejected"] and pilot.local_text(folder, digest) != row["text"]:
        raise ValueError(f"Changed primary: {folder}")
    return row


def cpu_evidence(folder, row):
    meta = pilot.load(folder / "result.json")
    expected = {
        "hash": row["input_sha256"],
        "device": "cpu",
        "code_revision": CODE,
        "model_revision": MODEL,
        "include_furniture": True,
    }
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Unmatched CPU evidence: {folder}")
    text = pilot.checked(folder / "page.md", meta["md_sha"]).decode()
    if not text.strip():
        raise ValueError(f"Empty CPU evidence: {folder}")

    # Ignore reordering, HTML span attributes and noisy isolated single digits.
    def numbers(s):
        return Counter(x for x in pilot.digits(s) if len(x) >= 2)

    spark, cpu = numbers(row["text"]), numbers(text)
    missing, extra = spark - cpu, cpu - spark
    return dict(
        md_sha=meta["md_sha"],
        spark_only=missing,
        cpu_only=extra,
        score=min(missing.total(), extra.total()),
    )


def plan(root, pleias=None):
    rows = []
    for path in sorted(root.glob("*/response.json")):
        key = path.parent.name
        if not re.fullmatch("[A-Za-z0-9-]+", key):
            raise ValueError("Invalid page ID")
        row = primary(path.parent)
        priority, flags = risk(row)
        rows.append(
            dict(
                id=key,
                digest=row["input_sha256"],
                response_sha256=sha256(path),
                priority=priority,
                flags=flags,
            )
        )
    if not rows:
        raise ValueError("No first-pass responses")
    rows.sort(key=lambda r: (-r["priority"], -len(r["flags"]), r["digest"]))
    for i, r in enumerate(rows):
        r["retry"] = i < len(rows) // 20 and r["priority"] >= 2
    # One blind control per complete hundred, chosen before looking at any alternatives.
    controls = sorted((r for r in rows if not r["flags"]), key=lambda r: r["digest"])
    for r in controls[: len(rows) // 100]:
        r["flags"].append("control")
    # Additional review only: never displace a retry or blind control.
    if pleias is not None:
        for item in rows:
            if not item["flags"]:
                key = item["id"]
                evidence = cpu_evidence(pleias / key, primary(root / key))
                item["pleias"] = evidence
                if evidence["score"] >= 4:
                    item["flags"].append("cpu-numbers")
    return rows


def cached(key, digest, cache):
    path = cache / f"{key}.json"
    if not path.exists():
        original = pilot.B / "llamaparse/agentic" / key
        if not (original / "result.json").is_file():
            return None
        result = pilot.load(original / "result.json")
        if result["hash"] != digest:
            return None
        raw = pilot.load(original / "response.json")
        if (
            pilot.checked(original / "page.md", result["md_sha"]).decode()
            != raw["markdown"]["pages"][0]["markdown"]
        ):
            raise ValueError(f"Changed hosted result: {key}")
        return pilot.hosted_text(raw)
    evidence = pilot.load(path)
    if evidence["input_sha256"] != digest or evidence["page"]["id"] != key:
        return None
    return pilot.checked(
        pilot.OUT / f"{key}.md", evidence["hashes"]["agentic"]
    ).decode()


def _typo_only_placement(detail):
    _, pa, pb = detail
    if len(pa) != len(pb):
        return False

    def norm(s):
        return re.sub(r"[^a-z0-9]", "", s.lower())

    return all(
        ta == tb
        and (
            norm(ra) == norm(rb)
            or (
                max(len(norm(ra)), len(norm(rb))) >= 5
                and Levenshtein.distance(norm(ra), norm(rb)) <= 2
            )
        )
        and (
            norm(ha) == norm(hb)
            or (
                max(len(norm(ha)), len(norm(hb))) >= 6
                and Levenshtein.distance(norm(ha), norm(hb)) <= 3
            )
        )
        for (ta, ra, ha), (tb, rb, hb) in zip(sorted(pa), sorted(pb))
    )


def _shape_diff(finding):
    if not (
        finding[0] == "table"
        and finding[1] == "full"
        and isinstance(finding[2], list)
        and len(finding[2]) == 2
        and isinstance(finding[2][0], list)
    ):
        return False
    a, b = finding[2]
    return len(a) != len(b) or any(x[1] != y[1] for x, y in zip(a, b))


def route(item, root, retries, cache):
    key = item["id"]
    digest = item["digest"]
    folder = root / key
    pilot.checked(folder / "response.json", item["response_sha256"])
    texts = {"spark": primary(folder)["text"]}
    reasons = list(item["flags"])
    if item["retry"]:
        retry = retries / key
        if not (retry / "response.json").exists():
            return dict(**item, state="awaiting-retry")
        row = pilot.load(retry / "response.json")
        if row["input_sha256"] != digest:
            raise ValueError(f"Unmatched retry: {key}")
        if row["rejected"] or row["finish"] != "stop":
            reasons.append("retry-failed")
        else:
            texts["full"] = pilot.local_text(retry, digest)
            if texts["full"] != row["text"]:
                raise ValueError(f"Changed retry: {key}")
    level, counts, findings = reconcile(texts)
    same_plain = "full" in texts and plain(texts["spark"]) == plain(texts["full"])
    real_critical = any(
        f[0] in CRITICAL and (f[0] != "placement" or not _typo_only_placement(f[2]))
        for f in findings
    )
    full_disagrees = (
        "full" in texts
        and not same_plain
        and (
            real_critical
            or any(f[0] == "number" for f in findings if f[1] == "full")
            or any(_shape_diff(f) for f in findings)
        )
    )
    escalate = (
        "failed" in reasons
        or "retry-failed" in reasons
        or item["priority"] >= 4
        or (item["priority"] >= 3 and "full" not in texts)
        or full_disagrees
    )
    state = "manual" if reasons else "unverified"
    if escalate:
        hosted = cached(key, digest, cache)
        if hosted is None:
            state = "api-approval-required"
        else:
            texts["agentic"] = hosted
            level, counts, findings = reconcile(texts)
            state = "cached-review"
    return dict(
        **item,
        state=state,
        reasons=reasons,
        level="red"
        if "failed" in reasons or "retry-failed" in reasons
        else level
        if len(texts) > 1 or counts
        else "unchecked",
        counts=counts,
        findings=findings,
        hashes={k: hashlib.sha256(t.encode()).hexdigest() for k, t in texts.items()},
    )


def run(root, out, retries, cache, frozen=None, pleias=None):
    if retries and (
        retries.resolve() == root.resolve()
        or pilot.load(retries / "settings.json").get("mm_processor_kwargs")
    ):
        raise ValueError("Expected separate full-resolution arm")
    rows = plan(root, pleias)
    if frozen and rows != pilot.load(frozen):
        raise ValueError("First pass or retry selection changed")
    out.mkdir(mode=0o700)
    save(out / "plan.json", rows)
    selected = [r for r in rows if r["retry"]]
    save(out / "retry.json", selected)
    if pleias is not None:
        save(
            out / "cpu-review.json",
            sorted(
                [r for r in rows if "cpu-numbers" in r["flags"]],
                key=lambda r: -r["pleias"]["score"],
            ),
        )
    if not retries:
        return
    results = [route(r, root, retries, cache) for r in rows]
    save(out / "results.json", results)
    save(
        out / "api-hold.json",
        [r for r in results if r["state"] == "api-approval-required"],
    )
    summary = dict(
        pages=len(rows),
        retries=len(selected),
        states=Counter(r["state"] for r in results),
        submitted=0,
    )
    save(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("primary", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--retries", type=Path)
    cli.add_argument("--cache", type=Path, default=pilot.VAR / "ocr-phase1-v2")
    cli.add_argument(
        "--plan",
        type=Path,
        help="Require exact match to a previously emitted plan.json",
    )
    cli.add_argument(
        "--pleias", type=Path, help="Optional matched CPU evidence directory"
    )
    args = cli.parse_args()
    run(args.primary, args.output, args.retries, args.cache, args.plan, args.pleias)
