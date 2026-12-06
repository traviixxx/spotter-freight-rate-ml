"""Money-level view of the reference price and a fingerprint of the reviewed working tree.

Usage: python -I v07_money_and_fingerprint.py <export of v2 working tree> <repo> <dir with v01_rows.csv.gz>
"""
import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd

E, R, W = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
files = [f for f in subprocess.run(["git", "-C", str(R), "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True).stdout.splitlines()
         if (R / f).is_file() and not f.startswith(("reports/review_v2_evidence/", "reports/Freight_V2_Review"))]
h = hashlib.sha256()
for f in sorted(files):
    h.update(f.encode())
    h.update(hashlib.sha256((R / f).read_bytes()).digest())
head = subprocess.run(["git", "-C", str(R), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"working-tree fingerprint: {len(files)} files, sha256 {h.hexdigest()[:16]} (HEAD {head})")
d = pd.read_csv(E / "reports/validation_pricing_decisions.csv")
has = d.p50_usd.notna()
c = d[has]
print(f"validation covered loads {len(c)}: sum model ${c.predicted_rate.sum():,.0f}, sum P50 ${c.p50_usd.sum():,.0f}, "
      f"difference ${c.p50_usd.sum() - c.predicted_rate.sum():,.0f} ({100 * (c.p50_usd.sum() / c.predicted_rate.sum() - 1):+.2f}%)")
r = c.p50_usd / c.predicted_rate - 1
print(f"   P50 below model by >5%: {100 * (r < -.05).mean():.1f}% of loads; above by >5%: {100 * (r > .05).mean():.1f}%; "
      f"by month mean: {c.assign(r=r).groupby(c.date.str[:7]).r.mean().mul(100).round(2).to_dict()}")
print(f"   uncovered loads: {int((~has).sum())} worth ${d.loc[~has, 'predicted_rate'].sum():,.0f} by the model "
      f"({100 * d.loc[~has, 'predicted_rate'].sum() / d.predicted_rate.sum():.1f}% of the book)")
t = pd.read_csv(W / "v01_rows.csv.gz")
cov = t[t.p50.notna()]
print(f"backtest covered rows {len(cov)}: actual ${cov.posted_rate.sum():,.0f}; P50 total error ${(cov.p50 - cov.posted_rate).sum():,.0f} "
      f"({100 * ((cov.p50.sum() / cov.posted_rate.sum()) - 1):+.2f}%), model ${(cov.model - cov.posted_rate).sum():,.0f} "
      f"({100 * ((cov.model.sum() / cov.posted_rate.sum()) - 1):+.2f}%)")
e_p, e_m = (cov.p50 / cov.posted_rate - 1).abs(), (cov.model / cov.posted_rate - 1).abs()
print(f"   |error| P90: P50 {100 * e_p.quantile(.9):.1f}% vs model {100 * e_m.quantile(.9):.1f}%; >10% off: P50 {100 * (e_p > .10).mean():.1f}% vs model {100 * (e_m > .10).mean():.2f}%")
