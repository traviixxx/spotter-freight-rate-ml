"""s01: Clean-room snapshot verification of v2/bid-ask-forecast (b6551c5) + doc/manifest parity."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str]) -> tuple[int, float, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
    return proc.returncode, dt, out


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python s01_repro_and_doc_audit.py <snapshot_dir> <work_repo_dir>")
    snap = Path(sys.argv[1]).resolve()
    repo = Path(sys.argv[2]).resolve()
    py = sys.executable

    env = dict(os.environ)
    env["MPLCONFIGDIR"] = "/tmp/mplconfig_s01"
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    print(f"=== S01: CLEAN SNAPSHOT VERIFICATION ({snap}) ===")
    print(f"Python executable: {py} ({sys.version.split()[0]})")

    # 1. Check JS runtime availability (README claims `node tests/test_sales_net.cjs && node tests/test_sales_chart.cjs`)
    node_bin = shutil.which("node")
    jsc_bin = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
    print(f"node_in_path: {node_bin}")
    print(f"jsc_available: {Path(jsc_bin).exists()}")

    # 2. Run Python unit tests & invariant tests on clean snapshot
    for label, cmd in [
        ("unittest_discover", [py, "-m", "unittest", "discover", "-s", "tests", "-v"]),
        ("invariant_tests", [py, "tests/test_invariants.py"]),
    ]:
        rc, dt, out = run_cmd(cmd, snap, env)
        lines = [ln for ln in out.splitlines() if ln.strip()]
        print(f"\n[{label}] rc={rc} elapsed={dt:.2f}s lines={len(lines)}")
        for ln in lines[-12:]:
            print(f"  {ln}")

    # 3. Run JS tests via node if available, else via jsc shim
    for js_test in ("tests/test_sales_net.cjs", "tests/test_sales_chart.cjs"):
        if node_bin:
            rc, dt, out = run_cmd([node_bin, js_test], snap, env)
            runner = "node"
        elif Path(jsc_bin).exists():
            shim = Path("/tmp/jsc_cjs_runner.js")
            shim.write_text(
                """
                const target = arguments[0];
                const root = arguments[1];
                let curDir = root + '/' + target.split('/').slice(0, -1).join('/');
                function normPath(base, rel) {
                  const parts = (base + '/' + rel).split('/');
                  const out = [];
                  for (const p of parts) {
                    if (!p || p === '.') continue;
                    if (p === '..') out.pop();
                    else out.push(p);
                  }
                  return '/' + out.join('/');
                }
                globalThis.module = { exports: {} };
                globalThis.exports = globalThis.module.exports;
                globalThis.require = function(p) {
                  if (p === 'node:assert/strict') {
                    return {
                      equal(a, b) { if (a !== b) throw new Error('Expected ' + a + ' === ' + b); },
                      ok(v) { if (!v) throw new Error('Expected truthy, got ' + v); },
                      deepEqual(a, b) {
                        if (JSON.stringify(a) !== JSON.stringify(b))
                          throw new Error('deepEqual failed: ' + JSON.stringify(a) + ' vs ' + JSON.stringify(b));
                      }
                    };
                  }
                  const full = normPath(curDir, p);
                  const prevDir = curDir;
                  const prevMod = globalThis.module;
                  curDir = full.split('/').slice(0, -1).join('/');
                  const m = { exports: {} };
                  globalThis.module = m;
                  load(full);
                  globalThis.module = prevMod;
                  curDir = prevDir;
                  return m.exports;
                };
                new Function(read(root + '/' + target))();
                print('PASS ' + target);
                """
            )
            rc, dt, out = run_cmd([jsc_bin, str(shim), "--", js_test, str(snap)], snap, env)
            runner = "jsc_shim"
        else:
            rc, dt, out, runner = -1, 0.0, "No JS runtime", "none"
        print(f"[{js_test} via {runner}] rc={rc} elapsed={dt:.2f}s out={out!r}")

    # 4. Run predict.py (default) & score.py & compare SHA-256 against committed files
    orig_hashes = {
        rel: sha256_file(snap / rel)
        for rel in (
            "validation_predictions.csv",
            "data/december_chart_inputs.csv",
            "reports/validation_pricing_decisions.csv",
            "reports/inference_summary.json",
            "reports/sales_reference.js",
            "reports/Sales_Mitigation_Dashboard.html",
        )
    }

    for label, cmd in [
        ("predict_default", [py, "predict.py"]),
        (
            "score_py",
            [
                py,
                "score.py",
                "--predictions",
                "validation_predictions.csv",
                "--december-predictions",
                "data/december_chart_inputs.csv",
            ],
        ),
        ("gen_sales_ref", [py, "-m", "src.generate_sales_reference"]),
        ("gen_mitigation", [py, "-m", "src.generate_mitigation_dashboard"]),
    ]:
        rc, dt, out = run_cmd(cmd, snap, env)
        print(f"\n[{label}] rc={rc} elapsed={dt:.2f}s")
        for ln in out.splitlines()[-5:]:
            print(f"  {ln}")

    print("\n=== SHA-256 PARITY AFTER RE-RUNNING PIPELINE ON COMMITTED ARTIFACT ===")
    for rel, h0 in orig_hashes.items():
        h1 = sha256_file(snap / rel)
        print(f"  {rel:44s} match={h0 == h1} sha256={h1[:16]}...")

    # 5. Audit documentation claims & version drift (b6551c5 vs working-tree V2.md & README.md)
    print("\n=== DOCUMENTATION & VERSION DRIFT AUDIT ===")
    v2_snap = (snap / "reports/V2.md").read_text()
    v2_work = (repo / "reports/V2.md").read_text()
    readme = (snap / "README.md").read_text()
    manifest = json.loads((snap / "models/freight_rate_model.manifest.json").read_text())

    checks = {
        "V2_md_modified_in_worktree": v2_snap != v2_work,
        "V2_md_stale_claim_direct_model_bypasses_horizon": (
            "Gọi model trực tiếp ngoài thời hạn vẫn có thể trả giá" in v2_work
        ),
        "V2_md_stale_claim_daily_90_band": (
            "Dải Advanced mục tiêu 90% mô tả bất định giá theo ngày" in v2_work
        ),
        "V2_md_stale_test_counts_8_and_7": (
            "8 unit test Python, 7 kiểm tra bất biến" in v2_work
        ),
        "README_stale_7_of_7_invariant_tests_line104": (
            "7/7 passing invariant tests" in readme
        ),
        "manifest_git_sha": manifest.get("git_sha"),
        "manifest_schema_version": manifest.get("model_meta", {}).get("schema_version"),
        "manifest_gate_version": manifest.get("model_meta", {}).get("gate_version"),
        "manifest_created_utc": manifest.get("created_utc"),
    }
    for k, v in checks.items():
        print(f"  {k}: {v}")

    # Count repo footprint of committed static JS/CSV/HTML artifacts
    sizes_mb = {}
    for rel in (
        "reports/sales_reference.js",
        "reports/validation_pricing_decisions.csv",
        "reports/ml_load_table.csv.gz",
        "reports/pricing_dashboard_data.js",
        "reports/Sales_Mitigation_Dashboard.html",
        "models/freight_rate_model.joblib",
        "models/mlp_d1_challenger.joblib",
    ):
        p = snap / rel
        if p.exists():
            sizes_mb[rel] = round(p.stat().st_size / (1024 * 1024), 3)
    print("\n=== ARTIFACT & STATIC PAYLOAD SIZES (MB) ===")
    for k, v in sizes_mb.items():
        print(f"  {k:44s} {v:7.3f} MB")
    print(f"  total_listed_mb:                             {sum(sizes_mb.values()):7.3f} MB")


if __name__ == "__main__":
    main()
