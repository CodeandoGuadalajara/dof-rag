#!/usr/bin/env python3
"""Isolated native-mode pilot; never rewrites baseline OCR or human decisions."""

import argparse
import json
import os
import time
from pathlib import Path

from scripts.ocr_benchmark import ROOT, atomic_write, sha256

PAGES = ["1930-p13-expanded-difficult", "1930-p04-expanded-difficult", "1999-p48-difficult"]
MODES = ("document_markdown", "document_structured", "paddle_table")


def model_config(root, mode):
    locks = json.loads((root / "models.lock.json").read_text())["models"]
    system = "paddleocr-vl-1.6-vllm" if mode == "paddle_table" else "ovisocr3"
    lock = next(item for item in locks if item["system"] == system)
    model = root / "hf-cache/hub" / ("models--" + lock["repository"].replace("/", "--")) / "snapshots" / lock["revision"]
    if not (model / "config.json").is_file():
        raise FileNotFoundError(model)
    prompt = "Table Recognition:" if mode == "paddle_table" else (model / "prompts" / f"{mode}.txt").read_text()
    return lock, model, prompt


def prepare(root, destination):
    from PIL import Image

    if destination.exists():
        raise FileExistsError("Use a new pilot output directory")
    inputs = []
    for page in PAGES:
        image = root / "images" / f"{page}.png"
        inputs.append({"id": page, "image": str(image.resolve()), "image_sha256": sha256(image), "scope": "whole page"})
    # Manually located against the page image, not inferred from gold text.
    # Normalized [left, top, right, bottom] fractions of the original PNG.
    crops = [("activo", (.08, .145, .89, .555)), ("pasivo", (.08, .565, .89, .83))]
    source = root / "images/1930-p13-expanded-difficult.png"
    image = Image.open(source)
    for label, box in crops:
        pixels = tuple(round(value * (image.width if i % 2 == 0 else image.height)) for i, value in enumerate(box))
        target = destination / "inputs" / f"1930-p13-{label}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        image.crop(pixels).save(target)
        inputs.append({
            "id": f"1930-p13-{label}", "image": str(target.resolve()), "image_sha256": sha256(target),
            "scope": "manually selected table crop; NOT automatic layout detection",
            "source_page": PAGES[0], "source_sha256": sha256(source), "crop_pixels": pixels,
        })
    settings = {"max_tokens": 8192, "temperature": 0.0, "seed": 1234}
    configs = {}
    for mode in MODES:
        lock, model, prompt = model_config(root, mode)
        configs[mode] = {"repository": lock["repository"], "revision": lock["revision"], "model": str(model.resolve()), "prompt": prompt}
    atomic_write(destination / "plan.json", json.dumps({"inputs": inputs, "configs": configs, "generation": settings}, indent=2))


def run(destination, family):
    from PIL import Image
    from vllm import LLM, SamplingParams

    plan = json.loads((destination / "plan.json").read_text())
    modes = plan.get("modes") or (MODES[:2] if family == "ovis" else MODES[2:])
    config = plan["configs"][modes[0]]
    inputs = plan["inputs"][:3] if family == "ovis" else plan["inputs"][3:]
    completed = set()
    for item in inputs:
        if sha256(Path(item["image"])) != item["image_sha256"]:
            raise ValueError("Input image changed")
        for mode in modes:
            base = destination / mode / item["id"]
            metadata_path = base.with_suffix(".json")
            raw_path = base.with_suffix(".txt")
            if metadata_path.exists() or raw_path.exists():
                if not plan.get("resume_completed") or not metadata_path.exists() or not raw_path.exists():
                    raise FileExistsError("Refusing to overwrite an attempt or partial output")
                previous = json.loads(metadata_path.read_text())
                expected = plan["configs"][mode]
                if previous["raw_sha256"] != sha256(raw_path) or previous["image_sha256"] != item["image_sha256"]:
                    raise ValueError("Completed output/input hash changed")
                if any(previous[key] != expected[key] for key in ("repository", "revision", "prompt")):
                    raise ValueError("Completed output model/prompt changed")
                if previous["generation"] != plan["generation"] or previous["runtime_settings"] != plan["runtime_settings"]:
                    raise ValueError("Completed output settings changed")
                completed.add((mode, item["id"]))
    if len(completed) == len(inputs) * len(modes):
        return  # Resume without allocating a model for already saved outputs.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    kwargs = {"gdn_prefill_backend": "triton"} if family == "ovis" else {"trust_remote_code": True}
    runtime_settings = plan.get("runtime_settings", {"gpu_memory_utilization": .35})
    model = LLM(model=config["model"], tensor_parallel_size=1,
                limit_mm_per_prompt={"image": 1}, max_model_len=32768, **runtime_settings, **kwargs)
    tokenizer = model.get_tokenizer()
    sampling = SamplingParams(**plan["generation"])
    for mode in modes:
        config = plan["configs"][mode]
        for item in inputs:
            if (mode, item["id"]) in completed:
                continue
            template_kwargs = {"enable_thinking": False} if family == "ovis" else {}
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": config["prompt"]}]}],
                tokenize=False, add_generation_prompt=True, **template_kwargs,
            )
            image = Image.open(item["image"]).convert("RGB")
            image_kwargs = ({"min_pixels": 448 * 448, "max_pixels": 2880 * 2880} if family == "ovis"
                            else {"size": {"shortest_edge": 112896, "longest_edge": 1003520}})
            started = time.perf_counter()
            if plan.get("record_events"):
                with (destination / "inference-events.jsonl").open("a") as events:
                    events.write(json.dumps({"id": item["id"], "event": "start", "timestamp": time.time()}) + "\n")
            result = model.generate([{"prompt": rendered, "multi_modal_data": {"image": image},
                                      "mm_processor_kwargs": {"images_kwargs": image_kwargs}}], sampling)[0].outputs[0]
            if plan.get("record_events"):
                with (destination / "inference-events.jsonl").open("a") as events:
                    events.write(json.dumps({"id": item["id"], "event": "finish", "timestamp": time.time()}) + "\n")
            # Raw text first, including malformed/truncated results. No cleanup/rescue.
            base = destination / mode / item["id"]
            atomic_write(base.with_suffix(".txt"), result.text)
            atomic_write(base.with_suffix(".json"), json.dumps({
                **item, "mode": mode, "repository": config["repository"], "revision": config["revision"],
                "prompt": config["prompt"], "generation": plan["generation"],
                "finish_reason": result.finish_reason, "latency_seconds": time.perf_counter() - started,
                "output_tokens": len(result.token_ids), "raw_sha256": sha256(base.with_suffix(".txt")),
                "runtime_settings": runtime_settings, "runtime": "vllm==0.22.1",
            }, ensure_ascii=False, indent=2))
            print(f"saved {mode}/{item['id']} {result.finish_reason}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "ovis", "paddle"])
    parser.add_argument("--root", type=Path, default=ROOT / "var/ocr-benchmark")
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.destination)
    else:
        run(args.destination, args.action)


if __name__ == "__main__":
    main()
