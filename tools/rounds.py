"""Round metadata for the BWS annotation study

A round is one blank BWS file sent out for annotation, together with the human
annotation sheet for it and every LLM annotation produced from it. All output
for a round lives under <LLM_annotations>/<round>/, and round.json records
which input file (with its SHA-256) and human sheet the round belongs to.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

META_FILE = "round.json"


class RoundInputMismatch(RuntimeError):
    """The round folder already belongs to a different input file."""


def resolve_round_dir(base: Path, name: str) -> Path:
    """<base>/<name>, rejecting names that would escape `base`."""
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError(f"invalid round name {name!r}: use a plain folder name")
    return base / name


def model_slug(model: str) -> str:
    """The directory name for a model: an HF name or a local path's last part."""
    return Path(model.rstrip("/\\")).name


def read_meta(round_dir: Path) -> dict:
    path = round_dir / META_FILE
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_meta(round_dir: Path, meta: dict) -> Path:
    round_dir.mkdir(parents=True, exist_ok=True)
    path = round_dir / META_FILE
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_input(round_dir: Path, input_path: Path, tuples: list[dict]) -> dict:
    """Record the blank BWS file this round is based on.

    Refuses to reuse a round folder for a different input file: the recorded
    SHA-256 must match, so results from two blank files can never be mixed.
    """
    input_path = input_path.resolve()
    digest = sha256_file(input_path)
    meta = read_meta(round_dir)
    previous = meta.get("input") or {}
    if previous.get("sha256") and previous["sha256"] != digest:
        raise RoundInputMismatch(
            f"round {round_dir.name!r} was already used for {previous.get('path')} "
            f"(sha256 {previous['sha256'][:12]}...), but {input_path} differs. "
            f"Use a different --round name, or delete {round_dir / META_FILE} "
            "if the input was replaced on purpose.")

    meta["round"] = round_dir.name
    meta.setdefault("created", _now())
    meta["input"] = {
        "path": str(input_path),
        "sha256": digest,
        "tuples": len(tuples),
        "pairs": len({member["pair_id"]
                      for tup in tuples for member in tup["members"]}),
    }
    meta["updated"] = _now()
    _write_meta(round_dir, meta)
    return meta


def record_model(round_dir: Path, backend: str, model: str,
                 name: str | None = None,
                 human_name: str | None = None) -> dict:
    """Record that `model` was used for this round.

    `name` is the output folder to key on (default: the model slug). An
    alignment run passes ``<slug>-<annotator>`` and `human_name`, so the
    standard and aligned runs are recorded as separate entries.
    """
    meta = read_meta(round_dir)
    meta["round"] = round_dir.name
    meta.setdefault("created", _now())
    entry = {"backend": backend, "model": model}
    if human_name:
        entry["human_alignment"] = human_name
    meta.setdefault("models", {})[name or model_slug(model)] = entry
    meta["updated"] = _now()
    _write_meta(round_dir, meta)
    return meta


def record_human(round_dir: Path, human_path: Path, name: str = "human") -> dict:
    """Record the human annotation sheet compared for this round."""
    human_path = human_path.resolve()
    meta = read_meta(round_dir)
    meta["round"] = round_dir.name
    meta.setdefault("created", _now())
    meta["human"] = {
        "name": name,
        "path": str(human_path),
        "sha256": sha256_file(human_path),
        "updated": _now(),
    }
    meta["updated"] = _now()
    _write_meta(round_dir, meta)
    return meta
