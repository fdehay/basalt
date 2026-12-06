#!/usr/bin/env python3
"""Attach the Step-3.7-Flash MTP and/or vision sidecar GGUFs to an existing .basalt pack.

The sidecars are appended as whole GGUF sections (mtp/gguf, vision/mmproj) without rewriting the pack's 84 GiB experts
section. Each append is journaled in --undo-dir; --rollback restores the pack byte for byte.

    python3 tools/convert/step35_sidecars.py --pack MODEL.basalt --mtp Step3.7-flash-mtp-Q8_0.gguf \
        --mmproj mmproj-step3.7-flash-f16.gguf --undo-dir ~/basalt/undo-step35
    python3 tools/convert/step35_sidecars.py --pack MODEL.basalt --undo-dir ~/basalt/undo-step35 --rollback
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelFile, append_section, undo_append  # noqa: E402

FINGERPRINT_BYTES = 64 << 20


def source_record(path: Path) -> dict:
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(FINGERPRINT_BYTES))
        f.seek(max(0, size - FINGERPRINT_BYTES))
        h.update(f.read(FINGERPRINT_BYTES))
    h.update(struct.pack("<Q", size))
    return {"path": path.name, "size": size, "fingerprint_sha256_first_last_64mib_and_size": h.hexdigest()}


def add_source(meta: dict, rec: dict) -> None:
    sources = meta.setdefault("sources", [])
    if not any(s.get("path") == rec["path"] and s.get("size") == rec["size"] for s in sources):
        sources.append(rec)


def mtp_meta(path: Path, n_main: int) -> dict:
    g = GGUFFile(path)
    m = g.metadata
    if m.get("general.architecture") != "step35":
        raise ValueError(f"{path}: not a step35 MTP GGUF")
    n_all = int(m.get("step35.block_count", 0))
    n_next = int(m.get("step35.nextn_predict_layers", 0))
    if n_main <= 0 or n_next <= 0 or n_all != n_main + n_next:
        raise ValueError(
            f"{path}: block_count {n_all} and nextn_predict_layers {n_next} do not extend the main {n_main} layers")
    layers = set(range(n_main, n_all))
    allowed_global = {"token_embd.weight", "output.weight", "output_norm.weight", "rope_freqs.weight"}
    bad = []
    for t in g.tensors:
        if t.name in allowed_global:
            continue
        parts = t.name.split(".")
        if len(parts) < 3 or parts[0] != "blk" or not parts[1].isdigit() or int(parts[1]) not in layers:
            bad.append(t.name)
    if bad:
        raise ValueError(f"{path}: tensors outside the NextN blocks: {bad[:4]}")
    return {
        "source": "gguf",
        "section": "mtp/gguf",
        "bytes": path.stat().st_size,
        "nextn_predict_layers": n_next,
        "layers": sorted(layers),
    }


def vision_meta(path: Path) -> dict:
    g = GGUFFile(path)
    m = g.metadata
    if m.get("general.architecture") != "clip" or m.get("general.type") != "mmproj":
        raise ValueError(f"{path}: not a vision projector GGUF")
    if m.get("clip.projector_type") != "step3vl":
        raise ValueError(f"{path}: projector is {m.get('clip.projector_type')!r}, expected 'step3vl'")
    if int(m.get("clip.vision.projection_dim", 0)) != 4096:
        raise ValueError(f"{path}: projection_dim is not the model's 4096")
    return {"mmproj": "vision/mmproj", "mmproj_bytes": path.stat().st_size, "extra": []}


def meta_of(pack: ModelFile) -> dict:
    return json.loads(pack.read("meta"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, help="the Step35 .basalt pack to extend")
    ap.add_argument("--mtp", help="the Step35 MTP/NextN GGUF sidecar")
    ap.add_argument("--mmproj", help="the Step3VL projector GGUF")
    ap.add_argument("--undo-dir", required=True, help="new directory for the append journals")
    ap.add_argument("--rollback", action="store_true", help="undo the appends journaled in --undo-dir")
    ap.add_argument("--dry-run", action="store_true", help="validate and print the plan, write nothing")
    a = ap.parse_args()

    pack_path = Path(a.pack)
    undo = Path(a.undo_dir)
    if a.rollback:
        for key in ("vision", "mtp"):
            journal = undo / key
            if journal.is_dir():
                undo_append(str(pack_path), str(journal))
                print(f"rolled back {key}")
        return
    if not a.mtp and not a.mmproj:
        ap.error("give --mtp and/or --mmproj")
    if not pack_path.is_file():
        ap.error(f"missing pack: {pack_path}")

    pack = ModelFile(str(pack_path))
    meta = meta_of(pack)
    if meta.get("arch") != "step35":
        ap.error(f"{pack_path}: not a step35 pack")
    n_main = int(meta.get("geometry", {}).get("block_count", 0))
    if n_main <= 0:
        ap.error(f"{pack_path}: meta.geometry has no block_count")

    plan = []
    if a.mtp:
        path = Path(a.mtp)
        if not path.is_file():
            ap.error(f"missing input: {path}")
        if "mtp/gguf" in pack.sections:
            ap.error(f"{pack_path}: already has an mtp/gguf section")
        plan.append(("mtp/gguf", path, "mtp", mtp_meta(path, n_main)))
    if a.mmproj:
        path = Path(a.mmproj)
        if not path.is_file():
            ap.error(f"missing input: {path}")
        if "vision/mmproj" in pack.sections:
            ap.error(f"{pack_path}: already has a vision/mmproj section")
        plan.append(("vision/mmproj", path, "vision", vision_meta(path)))

    for section, path, _, info in plan:
        print(f"{section}: {path} ({path.stat().st_size} bytes) -> {info}", flush=True)
    if a.dry_run:
        return

    for section, path, key, info in plan:
        meta = meta_of(ModelFile(str(pack_path)))   # the previous append's meta, when there are two
        meta[key] = info
        add_source(meta, source_record(path))
        blob = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        journal = undo / key
        if journal.exists():
            ap.error(f"{journal}: the undo directory already exists")
        append_section(str(pack_path), section, str(path), blob, str(journal))
        print(f"appended {section}; undo data in {journal}", flush=True)

    check = ModelFile(str(pack_path))
    for section, _, _, _ in plan:
        if not check.verify(section):
            raise SystemExit(f"{section}: SHA-256 mismatch after append")
    meta = meta_of(check)
    print(f"done: {pack_path} now has {len(check.names())} sections, {pack_path.stat().st_size} bytes; "
          f"mtp={meta.get('mtp') is not None}, vision={meta.get('vision') is not None}")


if __name__ == "__main__":
    main()