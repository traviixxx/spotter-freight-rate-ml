from __future__ import annotations

import hashlib
import importlib.metadata as meta
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

TRACKED_LIBS = ("numpy", "pandas", "scikit-learn", "scipy", "joblib")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def library_versions() -> dict[str, str]:
    vers: dict[str, str] = {"python": platform.python_version()}
    for pkg in TRACKED_LIBS:
        try:
            vers[pkg] = meta.version(pkg)
        except meta.PackageNotFoundError:
            vers[pkg] = "missing"
    return vers


def write_manifest(
    artifact_path: Path,
    data_path: Path,
    cutoff_date: str,
    horizon_days: int,
    conformal_q_by_tier: dict[str, float],
    model_meta: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    cutoff_ts = pd.Timestamp(cutoff_date)
    valid_until = (cutoff_ts + pd.Timedelta(days=horizon_days)).strftime("%Y-%m-%d")
    manifest = {
        "manifest_version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha(artifact_path.resolve().parent.parent),
        "artifact": {
            "path": str(artifact_path),
            "sha256": sha256_file(artifact_path),
            "bytes": artifact_path.stat().st_size,
        },
        "training_data": {
            "path": str(data_path),
            "sha256": sha256_file(data_path),
            "cutoff_date": cutoff_date,
            "horizon_days": horizon_days,
            "valid_until": valid_until,
        },
        "libraries": library_versions(),
        "conformal_q_by_tier": conformal_q_by_tier,
        "model_meta": model_meta,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def verify_manifest(
    manifest_path: Path,
    as_of_dates: pd.Series | None = None,
    check_data: bool = True,
) -> dict[str, Any]:
    """Verify artifact hash, library versions, and valid forecast horizon before serving."""
    if not manifest_path.is_file():
        raise SystemExit(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    errors: list[str] = []

    art_path = Path(manifest["artifact"]["path"])
    if not art_path.is_file():
        errors.append(f"artifact missing: {art_path}")
    elif sha256_file(art_path) != manifest["artifact"]["sha256"]:
        errors.append(f"artifact sha256 mismatch: {art_path}")

    if check_data:
        data_path = Path(manifest["training_data"]["path"])
        if data_path.is_file() and sha256_file(data_path) != manifest["training_data"]["sha256"]:
            errors.append(f"training data sha256 mismatch: {data_path}")

    cur_libs = library_versions()
    for pkg, expected in manifest.get("libraries", {}).items():
        if pkg == "python":
            continue
        if cur_libs.get(pkg) != expected:
            errors.append(f"library mismatch for {pkg}: expected {expected}, got {cur_libs.get(pkg)}")

    if as_of_dates is not None and len(as_of_dates) > 0:
        dts = pd.to_datetime(as_of_dates)
        cutoff = pd.Timestamp(manifest["training_data"]["cutoff_date"])
        valid_until = pd.Timestamp(manifest["training_data"]["valid_until"])
        if dts.min() <= cutoff:
            errors.append(f"scoring date {dts.min().date()} falls inside training window <= {cutoff.date()}")
        if dts.max() > valid_until:
            errors.append(f"scoring date {dts.max().date()} exceeds validated horizon {valid_until.date()}")

    if errors:
        raise SystemExit("Manifest verification FAILED:\n  - " + "\n  - ".join(errors))
    return manifest
