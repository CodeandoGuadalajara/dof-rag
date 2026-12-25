#!/usr/bin/env python3
"""Reusable single-engine pipelined native OCRia-1 GPU worker.

Top-level imports are stdlib-only so this script runs under the isolated vLLM venv
(`var/added-model-evaluation-2026-11-25/runtime-inkling-r2/venv/bin/python`).
Loads one full-resolution engine while CPU prepares chunk 0, then consumes
`chunks/chunk-NNN.ready.json` manifests as they arrive and runs any requested
full-resolution retries on the same warm engine.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
VAR = ROOT / "var"
B = VAR / "ocr100-v1"
MODEL_DIR = B / "native-v7/model"
PRECISION_REF = B / "native-v10/k3-c32"
SMOKE_IMAGE = B / "images/1930-p06-prose.png"
COORD_PYTHON = ROOT / ".venv/bin/python"
ARMS = {"primary": (3, 32), "full": (3, 32)}
CAP = {"primary": 4096}
LOOP = "<td></td>" * 64


def read_json(path: Path):
    return json.loads(path.read_bytes())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write_json(path: Path, obj, *, trailing_newline: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    if trailing_newline:
        text += "\n"
    data = text.encode("utf-8")
    tmp_name = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as tmp:
            tmp_name = tmp.name
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)


def settings(
    arm: str,
    model_dir: Path = MODEL_DIR,
    precision_ref_dir: Path = PRECISION_REF,
) -> dict:
    depth, slots = ARMS[arm]
    kw = dict(
        model=str(model_dir),
        dtype="bfloat16",
        max_model_len=32768,
        limit_mm_per_prompt={"image": 1, "video": 0},
        max_num_seqs=slots,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.70,
        kv_cache_memory_bytes=36 * 1024**3,
        compilation_config=dict(
            mode=0,
            cudagraph_mode="FULL_DECODE_ONLY",
            cudagraph_capture_sizes=[
                n * (depth + 1) for n in [1, 2, 4, *range(8, slots + 1, 4)]
            ],
        ),
        speculative_config={"method": "mtp", "num_speculative_tokens": depth},
        disable_log_stats=False,
        cudagraph_metrics=True,
        enforce_eager=False,
        mm_encoder_attn_backend="TORCH_SDPA",
        attention_config={"backend": "TRITON_ATTN"},
        generation_config="vllm",
        seed=1234,
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
    )
    if arm in CAP:
        kw["mm_processor_kwargs"] = {
            "images_kwargs": {
                "size": {"shortest_edge": 65536, "longest_edge": CAP[arm] * 1024}
            }
        }
    ref = read_json(precision_ref_dir / "settings.json")
    kw.update(quantization="online", quantization_config=ref["quantization_config"])
    return kw


def inspect_weights(model) -> dict[str, str]:
    return {
        name: str(param.dtype)
        for name, param in model.named_parameters()
        if param.ndim >= 2 and name.endswith("weight")
    }


def validate_dtypes(
    dtypes: dict[str, str], precision_ref_dir: Path = PRECISION_REF
) -> None:
    mlp = [
        v
        for k, v in dtypes.items()
        if "language_model.model.layers." in k and ".mlp." in k
    ]
    vision = [v for k, v in dtypes.items() if "visual." in k]
    assert len(mlp) >= 64 and vision, (len(mlp), len(vision))
    assert all("bfloat16" in v for v in vision), set(vision)
    assert all("float8" in v for v in mlp), set(mlp)
    ref = read_json(precision_ref_dir / "weights.json")
    expected = {k for k, v in ref.items() if "float8" in v}
    actual = {k for k, v in dtypes.items() if "float8" in v}
    assert len(expected) == 64 and actual == expected, (
        len(expected),
        len(actual),
        sorted(actual ^ expected)[:5],
    )


def counters(llm) -> dict[str, int]:
    return {
        m.name.removeprefix("vllm:spec_decode_num_"): int(m.value)
        for m in llm.get_metrics()
        if m.name
        in ("vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_accepted_tokens")
    }


def rejection(row: dict) -> str | None:
    if LOOP in row["text"] or row.get("stop_reason") == LOOP:
        return "empty-cell repetition"
    if row["finish"] != "stop":
        return row["finish"] or "unfinished"
    if not row["text"].strip():
        return "empty"
    if "<think>" in row["text"]:
        return "reasoning"
    return None


def build_messages(
    image_path: Path, expected_sha256: str | None, prompt_text: str
) -> list[dict]:
    image = image_path.read_bytes()
    if expected_sha256 is not None and sha256_bytes(image) != expected_sha256:
        raise ValueError(f"Input image SHA-256 mismatch: {image_path}")
    url = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    return [
        {"role": "system", "content": prompt_text},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]},
    ]


def _extract_output(result) -> dict:
    (out,) = result.outputs
    return {
        "text": out.text,
        "finish": out.finish_reason,
        "stop_reason": out.stop_reason,
        "prompt_tokens": len(result.prompt_token_ids),
        "tokens": len(out.token_ids),
    }


def _check_abort(attempt_dir: Path) -> None:
    stop_flag = attempt_dir / "stop.flag"
    if stop_flag.exists():
        raise RuntimeError("GPU worker aborted by stop.flag")
    failed = attempt_dir / "chunks/cpu.failed.json"
    if failed.is_file():
        info = read_json(failed)
        raise RuntimeError(f"CPU producer failed: {info.get('error', info)}")


def _wait_for_file(
    attempt_dir: Path, path: Path, poll_interval: float, *, timeout: float | None = None
) -> float:
    start = time.monotonic()
    while not path.is_file():
        _check_abort(attempt_dir)
        if timeout is not None and time.monotonic() - start > timeout:
            raise TimeoutError(f"Timed out waiting for {path}")
        time.sleep(poll_interval)
    return time.monotonic() - start


def _default_llm_factory(engine_kw: dict):
    from vllm import LLM

    return LLM(**engine_kw)


def _default_sampling_params():
    from vllm import SamplingParams

    return SamplingParams(
        temperature=0,
        max_tokens=24576,
        stop=[LOOP],
        include_stop_str_in_output=True,
    )


def _write_page_result(
    arm_dir: Path,
    key: str,
    record: dict,
    row: dict,
    amortized_seconds: float,
    arm: str,
) -> None:
    dest = arm_dir / key
    dest.mkdir(parents=True, exist_ok=True)
    row = dict(
        row,
        clockwise=record["clockwise"],
        input_sha256=record["input_sha256"],
        rejected=rejection(row),
    )
    atomic_write_json(dest / "response.json", row)
    if row["rejected"]:
        print(arm, key, "REJECTED", row["rejected"], flush=True)
        return
    md = row["text"].encode("utf-8")
    (dest / "page.md").write_bytes(md)
    atomic_write_json(
        dest / "result.json",
        {
            "hash": record["page"]["image_sha256"],
            "md_sha": sha256_bytes(md),
            "seconds": amortized_seconds,
        },
    )


def run_gpu_pipeline(
    attempt_dir: Path,
    *,
    model_dir: Path = MODEL_DIR,
    precision_ref_dir: Path = PRECISION_REF,
    smoke_image: Path = SMOKE_IMAGE,
    coordinator_python: Path = COORD_PYTHON,
    poll_interval: float = 0.25,
    llm_factory=None,
    sampling_params_factory=None,
    validate_weights: bool = True,
    check_systemd_env: bool = True,
    check_prompt_tokens: bool = True,
    coordinator_fn=None,
) -> dict:
    """Load one warm engine, overlap with CPU chunks, then run any full-res retries."""
    attempt_dir = Path(attempt_dir).resolve()
    if check_systemd_env:
        if (
            os.environ.get("DOF_ISOLATED_OCR") != "yes"
            or not os.getenv("INVOCATION_ID")
            or not __debug__
        ):
            raise RuntimeError("Isolated systemd trial required")
        unit = os.environ.get("DOF_OCR_UNIT")
        if unit and unit not in Path("/proc/self/cgroup").read_text():
            raise RuntimeError(f"Expected managed parent unit {unit} in cgroup")

    selection = read_json(attempt_dir / "selection.json")
    chunks: list[list[str]] = selection["chunks"]
    total_pages = selection["total_pages"]
    prompt_text = (model_dir / "prompt.txt").read_text()
    chunks_dir = attempt_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    image_root = attempt_dir.parent

    t_engine = time.monotonic()
    engine = settings("full", model_dir, precision_ref_dir)
    atomic_write_json(attempt_dir / "engine.json", engine)
    llm = (llm_factory or _default_llm_factory)(engine)
    (dtypes,) = llm.apply_model(inspect_weights)
    if validate_weights:
        validate_dtypes(dtypes, precision_ref_dir)
    engine_load_seconds = time.monotonic() - t_engine
    print(f"One engine loaded in {engine_load_seconds:.2f}s", flush=True)

    sampling_params = (sampling_params_factory or _default_sampling_params)()
    primary_kw = settings("primary", model_dir, precision_ref_dir)
    primary_out = attempt_dir / "batch/primary"
    primary_out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(primary_out / "settings.json", primary_kw)
    atomic_write_json(primary_out / "weights.json", dtypes, trailing_newline=False)

    def generate(msg_list, mm_kwargs, use_tqdm):
        return llm.chat(
            msg_list,
            sampling_params,
            mm_processor_kwargs=mm_kwargs,
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=use_tqdm,
        )

    warm = _extract_output(
        generate(
            [build_messages(smoke_image, None, prompt_text)],
            primary_kw.get("mm_processor_kwargs"),
            False,
        )[0]
    )
    atomic_write_json(primary_out / "smoke.json", warm)
    if rejection(warm) or "DIARIO" not in warm["text"].upper() or len(warm["text"]) <= 500:
        raise ValueError(f"Primary smoke check failed: {warm.get('finish')}")
    if check_prompt_tokens and warm["prompt_tokens"] != 5104:
        raise ValueError(f"Unexpected smoke prompt_tokens: {warm['prompt_tokens']}")
    print("primary smoke passed, prompt tokens", warm["prompt_tokens"], flush=True)

    before_primary = counters(llm)
    assert before_primary.get("draft_tokens", 0) > 0 and "accepted_tokens" in before_primary

    primary_begin = time.monotonic()
    primary_batch_seconds: list[float] = []
    cpu_wait_seconds: list[float] = []
    prompt_lengths: dict[str, int] = {}
    processed = 0

    for idx, expected_ids in enumerate(chunks):
        ready_path = chunks_dir / f"chunk-{idx:03d}.ready.json"
        waited = _wait_for_file(attempt_dir, ready_path, poll_interval)
        cpu_wait_seconds.append(waited)
        chunk_records = read_json(ready_path)
        if list(chunk_records.keys()) != expected_ids:
            raise ValueError(
                f"Chunk {idx} inventory mismatch: got {len(chunk_records)} keys"
            )
        msgs = [
            build_messages(
                image_root / chunk_records[key]["image"],
                chunk_records[key]["input_sha256"],
                prompt_text,
            )
            for key in expected_ids
        ]
        print(
            f"Submitting chunk {idx} ({len(expected_ids)} pages; "
            f"waited {waited:.2f}s for CPU)",
            flush=True,
        )
        start = time.monotonic()
        results = generate(msgs, primary_kw.get("mm_processor_kwargs"), len(expected_ids) > 1)
        elapsed = time.monotonic() - start
        primary_batch_seconds.append(elapsed)
        for key, res in zip(expected_ids, results, strict=True):
            row = _extract_output(res)
            prompt_lengths[key] = row["prompt_tokens"]
            _write_page_result(
                primary_out,
                key,
                chunk_records[key],
                row,
                elapsed / len(expected_ids),
                "primary",
            )
        processed += len(expected_ids)
        atomic_write_json(
            chunks_dir / f"chunk-{idx:03d}.done",
            {"chunk": idx, "pages": len(expected_ids), "seconds": elapsed},
        )
        print(
            f"primary {processed}/{total_pages} "
            f"{elapsed / len(expected_ids):.2f}s/page (chunk {idx})",
            flush=True,
        )

    primary_wall = time.monotonic() - primary_begin
    after_primary = counters(llm)
    mtp_primary = {k: after_primary[k] - v for k, v in before_primary.items()}
    assert (
        0 <= mtp_primary["accepted_tokens"] <= mtp_primary["draft_tokens"]
        and mtp_primary["draft_tokens"] > 0
    )
    if check_prompt_tokens and max(prompt_lengths.values()) > 5500:
        raise ValueError(f"4K cap drift: max prompt_tokens={max(prompt_lengths.values())}")

    # Wait for CPU final manifests (written immediately after the final chunk ready marker).
    _wait_for_file(attempt_dir, attempt_dir / "inputs.json", poll_interval, timeout=60)
    _wait_for_file(
        attempt_dir, attempt_dir / "preparation.json", poll_interval, timeout=60
    )
    inventory = read_json(attempt_dir / "inputs.json")
    primary_request_path = attempt_dir / "batch/primary-request.json"
    if not primary_request_path.exists():
        atomic_write_json(
            primary_request_path,
            {
                "batch": attempt_dir.name,
                "mode": "staged",
                "cap": CAP["primary"],
                "pages": inventory,
            },
        )

    primary_wall_data = {
        "seconds_per_page": primary_wall / total_pages,
        "batch_seconds": primary_batch_seconds,
        "cpu_wait_seconds": cpu_wait_seconds,
        "total_cpu_wait_seconds": sum(cpu_wait_seconds),
        "engine_load_seconds": engine_load_seconds,
        "pre_batch": before_primary,
        "mtp": mtp_primary,
    }
    atomic_write_json(primary_out / "wall.json", primary_wall_data)

    route_start = time.monotonic()
    if coordinator_fn is not None:
        coordinator_fn(attempt_dir)
    else:
        subprocess.run(
            [
                str(coordinator_python),
                "-m",
                "scripts.ocr_pipeline",
                "--manifest",
                str(attempt_dir),
                "--staged",
            ],
            cwd=ROOT,
            check=True,
            timeout=300,
        )
    routing_seconds = time.monotonic() - route_start
    atomic_write_json(attempt_dir / "routing.json", {"seconds": routing_seconds})

    retry_pages = read_json(attempt_dir / "batch/retry-request.json")["pages"]
    full_wall_data = None
    if retry_pages:
        inventory = read_json(attempt_dir / "inputs.json")
        retry_ids = [k for k in inventory if k in retry_pages]
        full_kw = settings("full", model_dir, precision_ref_dir)
        full_out = attempt_dir / "batch/full"
        full_out.mkdir(parents=True, exist_ok=True)
        atomic_write_json(full_out / "settings.json", full_kw)
        atomic_write_json(full_out / "weights.json", dtypes, trailing_newline=False)
        before_full = counters(llm)
        full_begin = time.monotonic()
        full_batch_seconds: list[float] = []
        full_prompt_lengths: dict[str, int] = {}
        for i in range(0, len(retry_ids), 100):
            keys = retry_ids[i : i + 100]
            msgs = [
                build_messages(
                    image_root / inventory[k]["image"],
                    inventory[k]["input_sha256"],
                    prompt_text,
                )
                for k in keys
            ]
            start = time.monotonic()
            results = generate(msgs, None, len(keys) > 1)
            elapsed = time.monotonic() - start
            full_batch_seconds.append(elapsed)
            for key, res in zip(keys, results, strict=True):
                row = _extract_output(res)
                full_prompt_lengths[key] = row["prompt_tokens"]
                _write_page_result(
                    full_out,
                    key,
                    inventory[key],
                    row,
                    elapsed / len(keys),
                    "full",
                )
            print(
                f"full {i + len(keys)}/{len(retry_ids)} "
                f"{elapsed / len(keys):.2f}s/page",
                flush=True,
            )
        full_wall = time.monotonic() - full_begin
        after_full = counters(llm)
        mtp_full = {k: after_full[k] - v for k, v in before_full.items()}
        assert (
            0 <= mtp_full["accepted_tokens"] <= mtp_full["draft_tokens"]
            and mtp_full["draft_tokens"] > 0
        )
        if check_prompt_tokens and any(
            full_prompt_lengths[k] <= prompt_lengths[k] for k in retry_ids
        ):
            raise ValueError("No resolution increase on full-resolution retry")
        full_wall_data = {
            "seconds_per_page": full_wall / len(retry_ids),
            "batch_seconds": full_batch_seconds,
            "pre_batch": before_full,
            "mtp": mtp_full,
        }
        atomic_write_json(full_out / "wall.json", full_wall_data)

    return {
        "primary": primary_wall_data,
        "full": full_wall_data,
        "routing_seconds": routing_seconds,
        "retries": len(retry_pages),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt_dir", type=Path)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--precision-ref", type=Path, default=PRECISION_REF)
    parser.add_argument("--smoke-image", type=Path, default=SMOKE_IMAGE)
    parser.add_argument("--poll-interval", type=float, default=0.25)
    args = parser.parse_args(argv)
    run_gpu_pipeline(
        args.attempt_dir,
        model_dir=args.model_dir,
        precision_ref_dir=args.precision_ref,
        smoke_image=args.smoke_image,
        poll_interval=args.poll_interval,
    )


if __name__ == "__main__":
    main()
