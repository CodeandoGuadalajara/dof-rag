"""Build an offline CPU evidence cache for the two frozen Spark pilot arms."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "var/ocr100-v1"
PLEIAS = BASE / "pleias-v1"
CODE = "14d2246283489bc55b9052fcc2af0586057f93a9"
MODEL = "c156e83be3c54dd39a61e2645a4c7bdc9a6da2c3"


def load(path):
    return json.loads(path.read_bytes())


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Hash mismatch: {path}")


def build(out):
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="4",
        RAYON_NUM_THREADS="4",
    )
    from pleias_ocr import PleiasOCR

    lock = load(PLEIAS / "model-lock.json")
    if lock["revision"] != MODEL:
        raise ValueError("Unexpected model")
    for item in lock["files"]:
        verify(PLEIAS / item["file"], item["sha256"])
    out.mkdir(mode=0o700)
    engine = PleiasOCR(PLEIAS / "onnx", threads=4, device="cpu")
    times = []
    for hold, arm, manifest in [
        (False, "native-v12/cap4096", "pages.json"),
        (True, "native-v13/hold-cap4096", "native-v1/holdout/pages.json"),
    ]:
        for page in load(BASE / manifest):
            key = page["id"]
            row = load(BASE / arm / key / "response.json")
            digest = row["input_sha256"]
            image = BASE / ("native-v1/holdout" if hold else "images") / f"{key}.png"
            verify(image, page["image_sha256"])
            rotation = row["clockwise"]
            if rotation:
                image = (
                    BASE
                    / ("native-v13" if hold else "orientation-v1/inputs")
                    / f"{key}-cw{rotation}.png"
                )
                verify(image, digest)
            elif digest != page["image_sha256"]:
                raise ValueError(key)
            dest = out / key
            if not hold and not rotation:
                src = PLEIAS / "cpu" / key
                meta = load(src / "result.json")
                if (
                    meta["hash"] != digest
                    or meta["device"] != "cpu"
                    or meta["model_revision"] != MODEL
                    or meta["code_revision"] != CODE
                ):
                    raise ValueError(key)
                verify(src / "page.md", meta["md_sha"])
                dest.symlink_to(src, target_is_directory=True)
                continue
            start = time.monotonic()
            result = engine.predict_file(str(image), include_furniture=True)
            elapsed = time.monotonic() - start
            if result["page"] != image.stem or not result["markdown"].strip():
                raise ValueError(key)
            dest.mkdir()
            md = result["markdown"].encode()
            (dest / "page.md").write_bytes(md)
            (dest / "raw.json").write_text(
                json.dumps(result["json"], ensure_ascii=False)
            )
            (dest / "result.json").write_text(
                json.dumps(
                    dict(
                        hash=digest,
                        md_sha=hashlib.sha256(md).hexdigest(),
                        device="cpu",
                        code_revision=CODE,
                        model_revision=MODEL,
                        seconds=elapsed,
                        include_furniture=True,
                        clockwise=rotation,
                    )
                )
            )
            times.append(elapsed)
            print(len(times), key, round(elapsed, 3), flush=True)
    print("fresh", len(times), "seconds", sum(times), flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
