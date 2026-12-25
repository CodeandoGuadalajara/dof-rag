#!/usr/bin/env python3
"""Managed systemd lifecycle wrapper, pipelined CPU+GPU supervisor, and auditor.

Coordinates bounded concurrent execution of:
  - `scripts/ocr_prep_worker.py prep` (Pleias CPU venv, CUDA_VISIBLE_DEVICES="")
  - `scripts/ocr_gpu_worker.py` (native vLLM OCRia-1 venv, DOF_ISOLATED_OCR="yes")

Never pauses TensorFold outside a verified managed systemd user unit with
`ExecStopPost=... restore`, `KillMode=control-group`, and `MemorySwapMax=0`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from scripts.ocr_benchmark import sha256
from scripts.ocr_pipeline import publish, staged_manifest
from scripts.ocr_route import pilot

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "var/ocr100-v1"
PLEIAS_PYTHON = B / "pleias-v1/venv/bin/python"
GPU_VENV = ROOT / "var/added-model-evaluation-2026-11-25/runtime-inkling-r2/venv"
GPU_PYTHON = GPU_VENV / "bin/python"
MODEL_DIR = B / "native-v7/model"
EXPECTED_WEIGHTS = B / "native-v6/mtp.safetensors"
EXPECTED_WEIGHTS_SHA256 = (
    "16d5ad582424056e0366d88a94b722745abb379dfde3ae37aef63a8a7b85f657"
)
COORD_PYTHON = ROOT / ".venv/bin/python"
CONTROL_PATH = B / "gpu-r1/control.py"


def load_control():
    spec = importlib.util.spec_from_file_location("ocr_gpu_control", CONTROL_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def verify_attempt_ready(attempt_dir: Path) -> dict:
    """Offline check of selection/plan integrity and unused attempt state."""
    attempt_dir = Path(attempt_dir).resolve()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled (__debug__)")
    if attempt_dir.is_symlink() or not attempt_dir.is_dir():
        raise RuntimeError(f"Attempt directory missing or symlink: {attempt_dir}")
    if (attempt_dir / "batch").exists() or (attempt_dir / "service-state.json").exists():
        raise RuntimeError(f"Attempt already used: {attempt_dir}")
    selection_path = attempt_dir / "selection.json"
    plan_path = attempt_dir / "plan.json"
    if not selection_path.is_file() or not plan_path.is_file():
        raise RuntimeError("selection.json and plan.json are required")
    plan_map = pilot.load(plan_path)
    for rel, expected_sha in plan_map.items():
        target = (attempt_dir.parent / rel).resolve()
        if not target.is_file() or sha256(target) != expected_sha:
            raise ValueError(f"Pinned file mismatch: {rel}")
    return pilot.load(selection_path)


def check(
    attempt_dir: Path,
    *,
    model_dir: Path = MODEL_DIR,
    expected_weights: Path = EXPECTED_WEIGHTS,
    expected_weights_sha: str = EXPECTED_WEIGHTS_SHA256,
    pleias_python: Path = PLEIAS_PYTHON,
    gpu_venv: Path = GPU_VENV,
) -> dict:
    """Verify attempt integrity, runtimes, weights, and live host safety before pausing TensorFold."""
    attempt_dir = Path(attempt_dir).resolve()
    selection = verify_attempt_ready(attempt_dir)
    c = load_control()

    safetensors = list(model_dir.glob("*.safetensors"))
    if len(safetensors) != 1 or safetensors[0].resolve() != expected_weights.resolve():
        raise RuntimeError(f"Unexpected weights in {model_dir}")
    if sha256(safetensors[0]) != expected_weights_sha:
        raise ValueError("Model weights SHA-256 mismatch")

    if (
        not pleias_python.is_file()
        or not (gpu_venv / "bin/python").is_file()
        or not (gpu_venv / "bin/ninja").is_file()
        or shutil.which("pdftoppm") is None
    ):
        raise RuntimeError("Missing required runtime binaries")

    avail, _ = c.mem()
    if avail < 24:
        raise RuntimeError(f"Insufficient available memory before start: {avail:.1f} GiB")
    if not c.active(c.MODEL) or not c.active(c.SCHEDULER) or not c.active("dof-human-eval-web"):
        raise RuntimeError("Expected production model, scheduler, and web active")
    if c.active("dof-rag-daily"):
        raise RuntimeError("Conflicting dof-rag-daily active")
    if len(c.gpu_pids().splitlines()) != 1:
        raise RuntimeError("Expected sole native TensorFold GPU compute owner")
    if "tensorfold-native" not in c.command(
        "nvidia-smi", "--query-compute-apps=name", "--format=csv,noheader"
    ) or "qwen38-flash-next-tf-v114" not in c.command(
        "docker", "ps", "--format", "{{.Names}}"
    ):
        raise RuntimeError("Unexpected GPU owner or container state")
    if any(
        ":8890 " in s or (":8888 " in s and "127.0.0.1:8888" not in s)
        for s in c.command("ss", "-ltn").splitlines()
    ):
        raise RuntimeError("Port conflict on 8890 or non-loopback 8888")

    stat = c.health()
    if (
        stat.get("status") != "ok"
        or stat.get("warming")
        or stat.get("live", {}).get("connections")
        or stat.get("live", {}).get("waiting")
    ):
        raise RuntimeError("Production chat busy or unhealthy")

    from dotenv import dotenv_values

    from human_eval.store import EvaluationStore

    env = dotenv_values(ROOT / "var/human-eval-local.env")
    db_path = Path(env.get("DOF_HUMAN_EVAL_DB") or ROOT / "var/human_evaluation.sqlite")
    with EvaluationStore(db_path)._connect() as conn:
        pending = conn.execute(
            "SELECT COUNT(*) FROM run_events e "
            "WHERE e.sequence = (SELECT MAX(sequence) FROM run_events WHERE run_id=e.run_id) "
            "AND e.event_type IN ('queued','started')"
        ).fetchone()[0]
    if pending:
        raise RuntimeError("Human-eval work queued/running; refusing interruption")

    print(
        f"preflight OK: {selection['total_pages']} pages, "
        f"{len(selection['chunks'])} chunks, {avail:.1f} GiB free",
        flush=True,
    )
    return selection


def _terminate_process(proc: subprocess.Popen, grace: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=grace)


def supervise_pipelined(
    attempt_dir: Path,
    cpu_cmd: list[str],
    gpu_cmd: list[str],
    *,
    env_cpu: dict[str, str],
    env_gpu: dict[str, str],
    guard_fn=None,
    power_fn=None,
    poll_interval: float = 3.0,
    cwd: Path = ROOT,
    grace: float = 10.0,
) -> dict:
    """Launch CPU and GPU workers concurrently, monitor guards, and propagate aborts cleanly."""
    attempt_dir = Path(attempt_dir).resolve()
    stop_flag = attempt_dir / "stop.flag"
    if stop_flag.exists():
        stop_flag.unlink()

    cpu_log_path = attempt_dir / "cpu.log"
    gpu_log_path = attempt_dir / "gpu.log"
    power_path = attempt_dir / "power.jsonl"

    t_start = time.monotonic()
    cpu_wall = None
    gpu_wall = None
    cpu_proc = None
    gpu_proc = None

    with (
        cpu_log_path.open("x") as cpu_log,
        gpu_log_path.open("x") as gpu_log,
        power_path.open("x") as power_file,
    ):
        try:
            cpu_proc = subprocess.Popen(
                cpu_cmd, cwd=cwd, env=env_cpu, stdout=cpu_log, stderr=subprocess.STDOUT
            )
            gpu_proc = subprocess.Popen(
                gpu_cmd, cwd=cwd, env=env_gpu, stdout=gpu_log, stderr=subprocess.STDOUT
            )
            while True:
                cpu_rc = cpu_proc.poll()
                gpu_rc = gpu_proc.poll()
                now = time.monotonic()
                if cpu_rc is not None and cpu_wall is None:
                    cpu_wall = now - t_start
                if gpu_rc is not None and gpu_wall is None:
                    gpu_wall = now - t_start

                if cpu_rc is not None and cpu_rc != 0:
                    stop_flag.write_text(f"cpu exited {cpu_rc}\n")
                    _terminate_process(gpu_proc, grace=grace)
                    raise RuntimeError(f"CPU worker exited {cpu_rc}")
                if gpu_rc is not None and gpu_rc != 0:
                    stop_flag.write_text(f"gpu exited {gpu_rc}\n")
                    _terminate_process(cpu_proc, grace=grace)
                    raise RuntimeError(f"GPU worker exited {gpu_rc}")
                if cpu_rc == 0 and gpu_rc == 0:
                    break

                if guard_fn is not None:
                    guard_fn()
                if power_fn is not None and gpu_rc is None:
                    draw = power_fn()
                    print(json.dumps([time.time(), draw]), file=power_file, flush=True)
                time.sleep(poll_interval)
        except BaseException:
            if not stop_flag.exists():
                stop_flag.write_text("supervisor abort\n")
            if cpu_proc is not None:
                _terminate_process(cpu_proc, grace=grace)
            if gpu_proc is not None:
                _terminate_process(gpu_proc, grace=grace)
            raise

    return {
        "wall": time.monotonic() - t_start,
        "cpu_wall": cpu_wall,
        "gpu_wall": gpu_wall,
    }


def _build_child_envs(attempt_dir: Path, unit_name: str, gpu_venv: Path) -> tuple[dict, dict]:
    base = {
        k: v for k, v in os.environ.items() if not k.startswith(("VLLM_", "LLAMA_ARG_"))
    }
    env_cpu = dict(base)
    env_cpu.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONPATH=str(ROOT),
    )
    env_gpu = dict(base)
    env_gpu.update(
        PATH=f"{gpu_venv}/bin:/usr/local/cuda/bin:{base.get('PATH', '/usr/bin:/bin')}",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        OMP_NUM_THREADS="4",
        MAX_JOBS="1",
        FLASHINFER_NVCC_THREADS="1",
        DOF_ISOLATED_OCR="yes",
        DOF_OCR_UNIT=unit_name,
        VLLM_CACHE_ROOT=str(attempt_dir / "cache"),
        TRITON_CACHE_DIR=str(attempt_dir / "triton"),
        CUDA_HOME="/usr/local/cuda",
        PYTHONPATH=str(ROOT),
    )
    return env_cpu, env_gpu


def run(
    attempt_dir: Path,
    unit_name: str,
    *,
    workers: int = 3,
    recycle: int = 90,
    max_ahead: int = 2,
    poll_interval: float = 3.0,
) -> dict:
    """Pause TensorFold inside a verified managed systemd unit and run overlapped CPU+GPU OCR."""
    attempt_dir = Path(attempt_dir).resolve()
    if (
        not os.getenv("INVOCATION_ID")
        or unit_name not in Path("/proc/self/cgroup").read_text()
        or not __debug__
    ):
        raise RuntimeError(f"Managed systemd parent {unit_name} required")

    c = load_control()
    props = c.command(
        "systemctl",
        "--user",
        "show",
        unit_name,
        "-p",
        "ExecStopPost",
        "-p",
        "KillMode",
        "-p",
        "MemorySwapMax",
    )
    if (
        "ocr_run_batch" not in props
        or "restore" not in props
        or "KillMode=control-group" not in props
        or "MemorySwapMax=0" not in props
    ):
        raise RuntimeError("Missing ExecStopPost restore, KillMode, or MemorySwapMax guard")

    t0 = time.monotonic()
    selection = check(attempt_dir)
    begin = time.monotonic()

    state = {"scheduler_paused": True, "model_paused": False}
    c.atomic_write(attempt_dir / "service-state.json", json.dumps(state))
    subprocess.run(["systemctl", "--user", "stop", c.SCHEDULER], check=True, timeout=90)
    h = c.health()
    if (
        h.get("warming")
        or h.get("live", {}).get("connections")
        or h.get("live", {}).get("waiting")
        or c.active("dof-rag-daily")
    ):
        raise RuntimeError("Production chat became busy while draining")
    state["model_paused"] = True
    c.atomic_write(attempt_dir / "service-state.json", json.dumps(state))
    subprocess.run(["systemctl", "--user", "stop", c.MODEL], check=True, timeout=150)
    avail, initial_swap = c.mem()
    if avail < 70 or c.active(c.MODEL) or c.gpu_pids():
        raise RuntimeError("GPU not cleared or < 70 GiB free after stopping model")

    stop_mem = threading.Event()
    threading.Thread(
        target=c.record_memory, args=(attempt_dir, stop_mem), daemon=True
    ).start()
    env_cpu, env_gpu = _build_child_envs(attempt_dir, unit_name, GPU_VENV)
    cpu_cmd = [
        str(PLEIAS_PYTHON),
        "-u",
        str(ROOT / "scripts/ocr_prep_worker.py"),
        "prep",
        str(attempt_dir),
        "--workers",
        str(workers),
        "--recycle",
        str(recycle),
        "--max-ahead",
        str(max_ahead),
    ]
    gpu_cmd = [
        str(GPU_PYTHON),
        "-u",
        str(ROOT / "scripts/ocr_gpu_worker.py"),
        str(attempt_dir),
    ]

    def guard():
        cur_avail, cur_swap = c.mem()
        if (
            cur_avail < 20
            or cur_swap - initial_swap >= 1
            or c.active(c.MODEL)
            or c.active("dof-rag-daily")
        ):
            raise RuntimeError(
                f"Resource guard tripped: avail={cur_avail:.1f}GiB "
                f"swap_delta={cur_swap - initial_swap:.2f}GiB"
            )

    def sample_power():
        return subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()

    timing = {
        "precheck": begin - t0,
        "prepare_pause": time.monotonic() - begin,
    }
    try:
        sup = supervise_pipelined(
            attempt_dir,
            cpu_cmd,
            gpu_cmd,
            env_cpu=env_cpu,
            env_gpu=env_gpu,
            guard_fn=guard,
            power_fn=sample_power,
            poll_interval=poll_interval,
        )
        asm_start = time.monotonic()
        status = staged_manifest(attempt_dir)
        timing["assembly"] = time.monotonic() - asm_start
        timing["worker_overlap_wall"] = sup["wall"]
        timing["cpu_wall"] = sup["cpu_wall"]
        timing["gpu_wall"] = sup["gpu_wall"]
        timing["routing"] = pilot.load(attempt_dir / "routing.json")["seconds"]
        primary_wall = pilot.load(attempt_dir / "batch/primary/wall.json")
        timing["engine_load"] = primary_wall["engine_load_seconds"]
        timing["cpu_wait_seconds"] = primary_wall["total_cpu_wait_seconds"]
        timing["primary"] = {
            "count": selection["total_pages"],
            "batch": selection["total_pages"] * primary_wall["seconds_per_page"],
        }
        if status["retries"]:
            full_wall = pilot.load(attempt_dir / "batch/full/wall.json")
            timing["full"] = {
                "count": status["retries"],
                "batch": status["retries"] * full_wall["seconds_per_page"],
            }
        assert (
            isinstance(status, dict)
            and status["pages"] == selection["total_pages"]
            and status["api_submissions"] == 0
        )
        timing["until_assembly"] = time.monotonic() - t0
        publish(attempt_dir / "timing.json", timing)
        print(json.dumps(timing, indent=2), flush=True)
        return timing
    finally:
        stop_mem.set()


def audit(attempt_dir: Path, *, require_restoration: bool = True) -> dict:
    """Verify completed batch artifacts and summarize workload/overlap timings (not accuracy)."""
    attempt_dir = Path(attempt_dir).resolve()
    out = attempt_dir / "batch"
    if require_restoration:
        health = pilot.load(attempt_dir / "restoration-proof.json")
        assert all(
            health[x] for x in ("model_active", "web_active", "scheduler_active")
        )
        assert (
            health["model_health"]["status"] == "ok"
            and not health["model_health"]["warming"]
        )

    selection = pilot.load(attempt_dir / "selection.json")
    inventory = pilot.load(attempt_dir / "inputs.json")
    prep = pilot.load(attempt_dir / "preparation.json")
    times = pilot.load(attempt_dir / "timing.json")
    summary = pilot.load(out / "summary.json")
    retries = pilot.load(out / "retry-request.json")["pages"]
    total = selection["total_pages"]
    assert len(inventory) == total
    assert len(retries) <= total // 20
    assert not summary["api_submissions"]

    editions = defaultdict(Counter)
    flags = Counter()
    levels = Counter()
    states = Counter()
    failures = []
    controls = []

    for key, record in inventory.items():
        report = pilot.load(out / f"{key}.json")
        assert (
            not report["quality_verified"]
            and not report["training_eligible"]
            and report["page"] == record["page"]
        )
        assert all((out / f).is_file() for f in report["links"].values())
        assert (
            sha256(out / report["links"]["scan"])
            == record["input_sha256"]
            == report["digest"]
        )
        ed = editions[key.split("-p")[0]]
        ed["pages"] += 1
        ed["retry"] += int(key in retries)
        ed[report["state"]] += 1
        states[report["state"]] += 1
        levels[report["level"]] += 1
        flags.update(set(report["reasons"]) | set(report["counts"]))
        if "control" in report["flags"]:
            controls.append(key)
        for arm in ["primary", "full"] if key in retries else ["primary"]:
            folder = out / arm / key
            row = pilot.load(folder / "response.json")
            assert row["input_sha256"] == record["input_sha256"]
            if row["rejected"]:
                failures.append([key, arm, row["rejected"]])
                continue
            assert row["finish"] == "stop"
            name = "spark" if arm == "primary" else "full"
            assert (
                pilot.checked(folder / "page.md", report["hashes"][name])
                == row["text"].encode("utf-8")
            )
            if name == "spark":
                assert sha256(out / f"{key}.md") == report["hashes"][name]

    assert dict(states) == summary["states"]
    assert len(editions) == len(selection["editions"])
    assert len(pilot.load(out / "api-hold.json")) == states["api-approval-required"]
    for ed_row in selection["editions"]:
        assert editions[ed_row["edition"]]["pages"] == ed_row["pages"]

    power_path = attempt_dir / "power.jsonl"
    power = (
        [
            float(v)
            for _, v in map(json.loads, power_path.read_text().splitlines())
            if str(v).replace(".", "", 1).isdigit()
        ]
        if power_path.is_file()
        else []
    )
    mem_path = attempt_dir / "memory-samples.jsonl"
    memory = (
        [json.loads(line) for line in mem_path.read_text().splitlines() if line.strip()]
        if mem_path.is_file()
        else []
    )

    processing = (
        times["primary"]["batch"]
        + times.get("full", {}).get("batch", 0)
        + times["routing"]
        + times["assembly"]
    )
    result = {
        "pages": total,
        "editions": {k: dict(v) for k, v in editions.items()},
        "states": dict(states),
        "levels": dict(levels),
        "flags": dict(flags),
        "retries": len(retries),
        "failures": failures,
        "controls": controls,
        "rotations": prep["rotations"],
        "processing_s_per_input": processing / total,
        "live_s_per_input": times["until_assembly"] / total,
        "cpu_prep_seconds": prep["seconds"],
        "cpu_wall_seconds": times.get("cpu_wall"),
        "cpu_wait_seconds": times.get("cpu_wait_seconds"),
        "mean_sampled_gpu_watts": mean(power) if power else None,
        "min_available_gib": (
            min(m["MemAvailable_kib"] for m in memory) / 1048576 if memory else None
        ),
        "verified": 0,
        "credits": 0,
    }
    publish(attempt_dir / "audit.json", result)
    print(
        "Audit complete:",
        result["states"],
        result["levels"],
        "rejections",
        len(failures),
        "live s/input",
        round(result["live_s_per_input"], 3),
        flush=True,
    )
    return result


def restore(attempt_dir: Path) -> None:
    attempt_dir = Path(attempt_dir).resolve()
    c = load_control()
    if (attempt_dir / "service-state.json").exists() and not c.active(c.MODEL):
        for _ in range(30):
            if not c.gpu_pids():
                break
            time.sleep(2)
        if c.gpu_pids():
            raise RuntimeError("GPU still occupied")
    c.lifecycle("restore", attempt_dir)
    if (attempt_dir / "timing.json").is_file():
        audit(attempt_dir, require_restoration=True)


def format_systemd_cmd(
    attempt_dir: Path,
    unit_name: str,
    *,
    runtime_max: str = "3h",
    workers: int = 3,
    recycle: int = 90,
    max_ahead: int = 2,
) -> str:
    attempt_dir = Path(attempt_dir).resolve()
    restore_cmd = (
        f"{COORD_PYTHON} -m scripts.ocr_run_batch restore {attempt_dir}"
    )
    run_cmd = [
        str(COORD_PYTHON),
        "-m",
        "scripts.ocr_run_batch",
        "run",
        str(attempt_dir),
        "--unit",
        unit_name,
        "--workers",
        str(workers),
        "--recycle",
        str(recycle),
        "--max-ahead",
        str(max_ahead),
    ]
    parts = [
        "systemd-run",
        "--user",
        f"--unit={unit_name}",
        f"--working-directory={ROOT}",
        f"--property=RuntimeMaxSec={runtime_max}",
        "--property=TimeoutStopSec=15min",
        "--property=KillMode=control-group",
        "--property=MemoryMax=64G",
        "--property=MemorySwapMax=0",
        "--property=CPUQuota=600%",
        f"--property=ExecStopPost={restore_cmd}",
        "--setenv=PYTHONPATH=" + str(ROOT),
        "--",
        *run_cmd,
    ]
    return " ".join(shlex.quote(p) for p in parts)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Preflight checks (read-only)")
    p_chk.add_argument("attempt_dir", type=Path)

    p_run = sub.add_parser("run", help="Run inside managed systemd parent")
    p_run.add_argument("attempt_dir", type=Path)
    p_run.add_argument("--unit", required=True)
    p_run.add_argument("--workers", type=int, default=3)
    p_run.add_argument("--recycle", type=int, default=90)
    p_run.add_argument("--max-ahead", type=int, default=2)

    p_res = sub.add_parser("restore", help="Restore TensorFold and audit if finished")
    p_res.add_argument("attempt_dir", type=Path)

    p_aud = sub.add_parser("audit", help="Verify completed attempt artifacts")
    p_aud.add_argument("attempt_dir", type=Path)
    p_aud.add_argument("--no-restoration-proof", action="store_true")

    p_cmd = sub.add_parser("systemd-cmd", help="Print bounded systemd-run command")
    p_cmd.add_argument("attempt_dir", type=Path)
    p_cmd.add_argument("--unit", required=True)
    p_cmd.add_argument("--runtime-max", default="3h")
    p_cmd.add_argument("--workers", type=int, default=3)
    p_cmd.add_argument("--recycle", type=int, default=90)
    p_cmd.add_argument("--max-ahead", type=int, default=2)

    args = parser.parse_args(argv)
    if args.cmd == "check":
        check(args.attempt_dir)
    elif args.cmd == "run":
        run(
            args.attempt_dir,
            args.unit,
            workers=args.workers,
            recycle=args.recycle,
            max_ahead=args.max_ahead,
        )
    elif args.cmd == "restore":
        restore(args.attempt_dir)
    elif args.cmd == "audit":
        audit(args.attempt_dir, require_restoration=not args.no_restoration_proof)
    else:
        print(
            format_systemd_cmd(
                args.attempt_dir,
                args.unit,
                runtime_max=args.runtime_max,
                workers=args.workers,
                recycle=args.recycle,
                max_ahead=args.max_ahead,
            )
        )


if __name__ == "__main__":
    main()
