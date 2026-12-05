"""Independent data audit of the f913a36 snapshot (no model code involved)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

SNAP = sys.argv[1]
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)

tr = pd.read_csv(f"{SNAP}/data/train_test.csv")
va = pd.read_csv(f"{SNAP}/data/validation.csv")
tr["dt"] = pd.to_datetime(tr["date"])
va["dt"] = pd.to_datetime(va["date"])


def hav(lat1, lon1, lat2, lon2):
    r = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


print("=" * 100)
print("1. SHAPE / DTYPES / DATE RANGE")
for name, d in (("train", tr), ("val", va)):
    print(f"\n[{name}] shape={d.shape}  dates {d['dt'].min().date()} .. {d['dt'].max().date()}  n_days={d['dt'].nunique()}")
    print(d.dtypes.to_string())
    per_day = d.groupby("dt").size()
    print(f"rows/day: min={per_day.min()} median={per_day.median()} max={per_day.max()}")
    print("rows by day-of-week (0=Mon):", d.groupby(d["dt"].dt.dayofweek).size().to_dict())
    full_range = pd.date_range(d["dt"].min(), d["dt"].max())
    print("missing calendar days:", len(set(full_range) - set(d["dt"].unique())))

print("\n" + "=" * 100)
print("2. DUPLICATES")
for name, d in (("train", tr), ("val", va)):
    feat_cols = [c for c in d.columns if c not in ("load_id", "dt")]
    print(f"[{name}] dup load_id={d['load_id'].duplicated().sum()}  full-row dup (excl. load_id)={d.duplicated(subset=feat_cols).sum()}")
    key = ["pickup", "delivery", "distance", "equipment", "weight", "date"]
    print(f"[{name}] dup on {key} = {d.duplicated(subset=key).sum()}")
print("load_id overlap train/val:", len(set(tr.load_id) & set(va.load_id)))
print("train load_id format ok:", tr["load_id"].str.fullmatch(r"TR-\d{6}").all(), "| val:", va["load_id"].str.fullmatch(r"TE-\d{6}").all())
print("train sorted by date:", tr["dt"].is_monotonic_increasing, "| val sorted by date:", va["dt"].is_monotonic_increasing)

print("\n" + "=" * 100)
print("3. MISSING VALUES")
print(pd.DataFrame({"train_na": tr.isna().sum(), "train_pct": (tr.isna().mean() * 100).round(3), "val_na": va.isna().sum(), "val_pct": (va.isna().mean() * 100).round(3)}).to_string())

print("\n" + "=" * 100)
print("4. WEIGHT")
for name, d in (("train", tr), ("val", va)):
    w = d["weight"]
    print(f"[{name}] neg={int((w < 0).sum())} zero={int((w == 0).sum())} na={int(w.isna().sum())} >48000={int((w > 48000).sum())} ==47500={int((w == 47500).sum())} >=47500={int((w >= 47500).sum())}")
    print(f"   positive weight quantiles: {w[w > 0].quantile([0, .001, .01, .05, .25, .5, .75, .95, .99, .999, 1]).round(0).to_dict()}")
    print(f"   negative weight quantiles: {w[w < 0].quantile([0, .05, .5, .95, 1]).round(0).to_dict()}")
    print(f"   abs(negative) vs positive mean: {w[w < 0].abs().mean():.0f} vs {w[w > 0].mean():.0f}; median {w[w < 0].abs().median():.0f} vs {w[w > 0].median():.0f}")
    print("   missing-weight share by equipment:", d.groupby("equipment")["weight"].apply(lambda s: round(s.isna().mean() * 100, 2)).to_dict())
    print("   negative-weight share by equipment:", d.groupby("equipment")["weight"].apply(lambda s: round((s < 0).mean() * 100, 2)).to_dict())

print("\n" + "=" * 100)
print("5. EQUIPMENT")
print(pd.DataFrame({"train": tr["equipment"].value_counts(dropna=False), "val": va["equipment"].value_counts(dropna=False)}).to_string())
print("share train:", (tr["equipment"].value_counts(normalize=True) * 100).round(2).to_dict())
print("share val  :", (va["equipment"].value_counts(normalize=True) * 100).round(2).to_dict())

print("\n" + "=" * 100)
print("6. CITIES / COORDINATES")
tr_c = set(tr.pickup) | set(tr.delivery)
va_c = set(va.pickup) | set(va.delivery)
unseen = sorted(va_c - tr_c)
print(f"train cities={len(tr_c)}  val cities={len(va_c)}  unseen in val={len(unseen)} -> {unseen}")
print("train pickup cities:", tr.pickup.nunique(), " delivery cities:", tr.delivery.nunique())
m_unseen = va.pickup.isin(unseen) | va.delivery.isin(unseen)
print(f"val loads touching an unseen city: {int(m_unseen.sum())} ({m_unseen.mean() * 100:.2f}%)")
print(f"   unseen as pickup only={int((va.pickup.isin(unseen) & ~va.delivery.isin(unseen)).sum())} delivery only={int((~va.pickup.isin(unseen) & va.delivery.isin(unseen)).sum())} both={int((va.pickup.isin(unseen) & va.delivery.isin(unseen)).sum())}")
tr_lanes = set(zip(tr.pickup, tr.delivery))
va_lane = list(zip(va.pickup, va.delivery))
m_unseen_lane = np.array([l not in tr_lanes for l in va_lane])
print(f"val loads on a lane never seen in train: {int(m_unseen_lane.sum())} ({m_unseen_lane.mean() * 100:.2f}%)  | of which lane unseen but both cities seen: {int((m_unseen_lane & ~m_unseen.values).sum())}")
print(f"train unique lanes={len(tr_lanes)} of possible {len(tr_c) * (len(tr_c) - 1)}  | val unique lanes={len(set(va_lane))}")
lane_cnt = tr.groupby(["pickup", "delivery"]).size()
print("train loads per lane quantiles:", lane_cnt.quantile([0, .05, .25, .5, .75, .95, 1]).to_dict(), " mean=", round(lane_cnt.mean(), 2))
print("same-city loads (pickup==delivery): train", int((tr.pickup == tr.delivery).sum()), "val", int((va.pickup == va.delivery).sum()))
for name, d in (("train", tr), ("val", va)):
    p = d.groupby("pickup")[["pickup_lat", "pickup_lon"]].nunique().max().to_dict()
    q = d.groupby("delivery")[["delivery_lat", "delivery_lon"]].nunique().max().to_dict()
    print(f"[{name}] max distinct coords per city: pickup {p} delivery {q}")
allc = pd.concat([
    tr[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1).assign(src="tr_p"),
    tr[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1).assign(src="tr_d"),
    va[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1).assign(src="va_p"),
    va[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1).assign(src="va_d"),
]).drop_duplicates()
per_city = allc.groupby("city")[["lat", "lon"]].nunique()
print("cities whose coordinates differ across pickup/delivery/train/val:", int(((per_city.lat > 1) | (per_city.lon > 1)).sum()))
print("coordinate bounding box (all cities): lat", allc.lat.min(), allc.lat.max(), " lon", allc.lon.min(), allc.lon.max())
city_xy = allc.drop_duplicates("city").set_index("city")[["lat", "lon"]]
print("\nUnseen validation cities and their nearest TRAIN city (haversine miles):")
tr_xy = city_xy.loc[sorted(tr_c)]
for c in unseen:
    d = hav(city_xy.loc[c, "lat"], city_xy.loc[c, "lon"], tr_xy.lat.values, tr_xy.lon.values)
    j = np.argsort(d)[:3]
    n_loads = int((va.pickup.eq(c) | va.delivery.eq(c)).sum())
    print(f"   {c:12s} ({city_xy.loc[c, 'lat']:.2f},{city_xy.loc[c, 'lon']:.2f}) val_loads={n_loads:4d} nearest: " + ", ".join(f"{tr_xy.index[k]} {d[k]:.0f}mi" for k in j))
# nearest-neighbour distance distribution among train cities, for context
nn = []
for c in tr_xy.index:
    d = hav(tr_xy.loc[c, "lat"], tr_xy.loc[c, "lon"], tr_xy.lat.values, tr_xy.lon.values)
    nn.append(np.sort(d)[1])
print("train-city nearest-neighbour distance quantiles (mi):", pd.Series(nn).quantile([0, .25, .5, .75, .9, 1]).round(0).to_dict())
city_xy.to_csv(f"{sys.argv[2]}/city_xy.csv")

print("\n" + "=" * 100)
print("7. DISTANCE vs HAVERSINE")
for name, d in (("train", tr), ("val", va)):
    h = hav(d.pickup_lat.values, d.pickup_lon.values, d.delivery_lat.values, d.delivery_lon.values)
    circ = d["distance"].values / np.maximum(h, 1)
    print(f"[{name}] distance quantiles: {d['distance'].quantile([0, .001, .01, .05, .25, .5, .75, .95, .99, 1]).round(1).to_dict()}")
    print(f"   distance<=0: {int((d['distance'] <= 0).sum())}  na: {int(d['distance'].isna().sum())}  distance<haversine: {int((d['distance'].values < h).sum())}")
    print(f"   circuity quantiles: {pd.Series(circ).quantile([0, .001, .01, .25, .5, .75, .99, .999, 1]).round(4).to_dict()}")
    lane_d = d.groupby(["pickup", "delivery"])["distance"].agg(["nunique", "min", "max", "std"])
    print(f"   lanes with >1 distinct distance: {int((lane_d['nunique'] > 1).sum())} / {len(lane_d)}; max within-lane relative spread={((lane_d['max'] - lane_d['min']) / lane_d['min']).max():.4f}")

print("\n" + "=" * 100)
print("8. MARKET INDEX")
for name, d in (("train", tr), ("val", va)):
    mi = d["market_index"]
    daily = d.groupby("dt")["market_index"].agg(["mean", "std", "count"])
    print(f"[{name}] na={int(mi.isna().sum())} overall mean={mi.mean():.4f} std={mi.std():.4f} min={mi.min():.4f} max={mi.max():.4f}")
    print(f"   daily mean range: {daily['mean'].min():.4f} .. {daily['mean'].max():.4f}; mean within-day std={daily['std'].mean():.4f}; std of daily means={daily['mean'].std():.4f}")
    dow = d.groupby(d["dt"].dt.dayofweek)["market_index"].mean()
    print("   DOW effect (mean - overall):", (dow - mi.mean()).round(4).to_dict())
    print("   monthly mean:", d.groupby(d["dt"].dt.month)["market_index"].mean().round(4).to_dict())
    print("   missing share by dow:", d.groupby(d["dt"].dt.dayofweek)["market_index"].apply(lambda s: round(s.isna().mean() * 100, 2)).to_dict())

print("\n" + "=" * 100)
print("9. TARGET / RPM")
tr["rpm"] = tr["posted_rate"] / tr["distance"]
print("posted_rate quantiles:", tr["posted_rate"].quantile([0, .001, .01, .05, .25, .5, .75, .95, .99, .999, 1]).round(2).to_dict())
print("posted_rate <=0:", int((tr.posted_rate <= 0).sum()), " na:", int(tr.posted_rate.isna().sum()))
print("rpm quantiles:", tr["rpm"].quantile([0, .001, .005, .01, .02, .05, .25, .5, .75, .95, .98, .99, .995, .999, 1]).round(3).to_dict())
lo, hi = (tr.rpm <= 1.30), (tr.rpm >= 3.80)
print(f"rpm<=1.30: {int(lo.sum())}  rpm>=3.80: {int(hi.sum())}  total outside band: {int((lo | hi).sum())} ({(lo | hi).mean() * 100:.3f}%)")
# histogram around the band edges to see whether the band cuts into the legit mass
bins = [0, 0.5, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0, 3.2, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4.0, 4.5, 5, 6, 8, 12, 30]
print("rpm histogram:")
print(pd.cut(tr.rpm, bins).value_counts().sort_index().to_string())
tr["dist_bucket"] = pd.cut(tr["distance"], [0, 200, 300, 500, 800, 1200, 1800, 2500, 4000])
print("\nrpm by distance bucket (all rows):")
print(tr.groupby("dist_bucket", observed=True)["rpm"].describe(percentiles=[.01, .5, .99]).round(3).to_string())
print("\nrpm by equipment (rows inside band):")
print(tr[~(lo | hi)].groupby("equipment")["rpm"].describe(percentiles=[.001, .01, .5, .99, .999]).round(3).to_string())
print("\nrows outside band by distance bucket:")
print(tr.assign(out=(lo | hi)).groupby("dist_bucket", observed=True)["out"].agg(["sum", "mean", "size"]).round(4).to_string())
print("rows outside band by equipment:")
print(tr.assign(out=(lo | hi)).groupby("equipment")["out"].agg(["sum", "mean", "size"]).round(4).to_string())
print("rows outside band by month:")
print(tr.assign(out=(lo | hi)).groupby(tr.dt.dt.month)["out"].agg(["sum", "mean", "size"]).round(4).to_string())

print("\n" + "=" * 100)
print("10. QUOTE SIGNAL")
tr_in = tr[~(lo | hi)]
print("monthly corr(quote_signal, rpm) on in-band rows:", tr_in.groupby(tr_in.dt.dt.month).apply(lambda g: round(g["quote_signal"].corr(g["rpm"]), 3), include_groups=False).to_dict())
print("train quote_signal mean/std:", round(tr.quote_signal.mean(), 4), round(tr.quote_signal.std(), 4), " na:", int(tr.quote_signal.isna().sum()))
print("val   quote_signal mean/std:", round(va.quote_signal.mean(), 4), round(va.quote_signal.std(), 4), " na:", int(va.quote_signal.isna().sum()))
print("val corr(quote_signal, distance):", round(va.quote_signal.corr(va.distance), 4), " corr with market_index:", round(va.quote_signal.corr(va.market_index), 4))
print("train monthly quote_signal mean:", tr.groupby(tr.dt.dt.month)["quote_signal"].mean().round(3).to_dict())
print("train monthly quote_signal std :", tr.groupby(tr.dt.dt.month)["quote_signal"].std().round(3).to_dict())
print("val monthly quote_signal mean/std:", va.groupby(va.dt.dt.month)["quote_signal"].agg(["mean", "std"]).round(3).to_dict())

print("\n" + "=" * 100)
print("11. COVARIATE SHIFT train -> val (seen-city loads only vs all)")
for col in ["distance", "weight", "market_index"]:
    a, b = tr[col].dropna(), va[col].dropna()
    print(f"{col:13s} train mean={a.mean():.3f} med={a.median():.3f} p1={a.quantile(.01):.3f} p99={a.quantile(.99):.3f} | val mean={b.mean():.3f} med={b.median():.3f} p1={b.quantile(.01):.3f} p99={b.quantile(.99):.3f}")
print("val rows with market_index below train daily-mean min or above max:")
tr_daily = tr.groupby("dt")["market_index"].mean()
va_daily = va.groupby("dt")["market_index"].mean()
print(f"   train daily mean range {tr_daily.min():.4f}..{tr_daily.max():.4f}; val daily mean range {va_daily.min():.4f}..{va_daily.max():.4f}")
print(f"   val days with daily mean < train min: {int((va_daily < tr_daily.min()).sum())}/{len(va_daily)}; > train max: {int((va_daily > tr_daily.max()).sum())}/{len(va_daily)}")
print(f"   val rows with market_index < train row-level min ({tr.market_index.min():.4f}): {int((va.market_index < tr.market_index.min()).sum())}; > max ({tr.market_index.max():.4f}): {int((va.market_index > tr.market_index.max()).sum())}")
print("distance outside train range in val:", int(((va.distance < tr.distance.min()) | (va.distance > tr.distance.max())).sum()))
