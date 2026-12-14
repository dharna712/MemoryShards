"""
Event clustering on REAL labelled photo collections: the SED 2012 Social Event Detection dataset
(Papadopoulos et al., ACM MMSys 2013; 167,332 Creative Commons Flickr photos, 149 labelled events).

Ground truth: data/raw/sed2012/{soccer,indignados,technical}_events.txt, one event per line (photo ids).
Metadata: sed2012_metadata.xml (dateTaken = camera time, <location> for geotagged photos). Only metadata is used.

A "collection" is one Flickr user's labelled photos (the photos that user contributed to any of the 149 events),
which is the closest public analogue to a personal photo collection. For each collection we run cluster_events()
exactly as build_timeline uses it and score pairwise precision / recall / F1 against the true events.
  A. geotagged labelled photos only (the stage's intended input)
  B. all labelled photos; photos without GPS become singleton events (the deployed behaviour)
  C. scale grid (geo km x time h) on A, to check the hand-set defaults on real data
Collections with >= 2 photos are scored; we also report the subset with >= 2 true events (the hard case).

Output: report/sed2012_events.json
"""
import json, sys, xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cluster_events import cluster_events

D = HERE.parent / "data" / "raw" / "sed2012"
ev = {}
for n, f in enumerate(("soccer_events.txt", "indignados_events.txt", "technical_events.txt")):
    for k, line in enumerate((D / f).read_text().splitlines()):
        for pid in line.replace(" ", "").split(","):
            if pid.strip():
                ev[pid.strip()] = f"{n}_{k}"
print("labelled photos", len(ev), "events", len(set(ev.values())), flush=True)

meta = {}
for _, el in ET.iterparse(D / "sed2012_metadata.xml", events=("end",)):
    if el.tag != "photo":
        continue
    pid = el.get("id")
    if pid in ev:
        loc = el.find("location")
        try:
            t = datetime.strptime(el.get("dateTaken")[:19], "%Y-%m-%d %H:%M:%S")
        except Exception:
            t = None
        meta[pid] = dict(user=el.get("username"), timestamp=t,
                         lat=float(loc.get("latitude")) if loc is not None else None,
                         lon=float(loc.get("longitude")) if loc is not None else None, truth=ev[pid])
    el.clear()
print("labelled photos found in metadata", len(meta), "with GPS", sum(m["lat"] is not None for m in meta.values()), flush=True)

users = defaultdict(list)
for pid, m in meta.items():
    if m["timestamp"] is not None:
        users[m["user"]].append(m)


def prf(tr, pr):
    tr, pr = np.asarray(tr), np.asarray(pr)
    st = tr[:, None] == tr[None, :]; sp = pr[:, None] == pr[None, :]; iu = np.triu_indices(len(tr), 1)
    t, p = st[iu], sp[iu]; tp = int((t & p).sum()); fp = int((~t & p).sum()); fn = int((t & ~p).sum())
    return tp, fp, fn


def run(recs, geo, hrs):
    with_gps = [dict(r) for r in recs if r["lat"] is not None]
    lab, tr, nxt = [], [], -2
    if with_gps:
        for r in cluster_events(with_gps, geo_scale_km=geo, time_scale_hours=hrs):
            if r["cluster"] == -1:
                lab.append(nxt); nxt -= 1
            else:
                lab.append(r["cluster"])
            tr.append(r["truth"])
    for r in recs:
        if r["lat"] is None:
            lab.append(nxt); nxt -= 1; tr.append(r["truth"])
    return tr, lab


def score(collections, geo=1.0, hrs=3.0, gps_only=True):
    TP = FP = FN = 0; f1s = []; exact = []
    for recs in collections:
        rs = [r for r in recs if (r["lat"] is not None or not gps_only)]
        if len(rs) < 2:
            continue
        tr, lab = run(rs, geo, hrs)
        tp, fp, fn = prf(tr, lab); TP += tp; FP += fp; FN += fn
        p = tp / (tp + fp) if tp + fp else 1.0; r = tp / (tp + fn) if tp + fn else 1.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0); exact.append(len(set(lab)) == len(set(tr)))
    P = TP / (TP + FP) if TP + FP else 1.0; Rc = TP / (TP + FN) if TP + FN else 1.0
    return dict(collections=len(f1s), pooled_precision=P, pooled_recall=Rc, pooled_f1=2 * P * Rc / (P + Rc) if P + Rc else 0.0,
                mean_f1=float(np.mean(f1s)) if f1s else None, exact_event_count=float(np.mean(exact)) if exact else None)


cols = list(users.values())
multi = [c for c in cols if len({r["truth"] for r in c if r["lat"] is not None}) >= 2]
multi_all = [c for c in cols if len({r["truth"] for r in c}) >= 2]
R = {"labelled_photos": len(ev), "events": len(set(ev.values())), "labelled_with_meta": len(meta),
     "labelled_with_gps": sum(m["lat"] is not None for m in meta.values()), "users": len(cols),
     "users_ge2_events_gps": len(multi), "users_ge2_events_all": len(multi_all)}
R["A_gps_only_all"] = score(cols)
R["A_gps_only_multi_event"] = score(multi)
R["B_all_photos_all"] = score(cols, gps_only=False)
R["B_all_photos_multi_event"] = score(multi_all, gps_only=False)
print(json.dumps(R, indent=1), flush=True)
R["C_grid_multi_event"] = {}
for g in (0.25, 0.5, 1.0, 2.0, 5.0):
    for h in (1.0, 3.0, 6.0, 12.0, 24.0):
        s = score(multi, g, h); R["C_grid_multi_event"][f"{g}|{h}"] = s
        print(f"geo {g} km time {h} h: pooled F1 {s['pooled_f1']:.3f} P {s['pooled_precision']:.3f} R {s['pooled_recall']:.3f} mean F1 {s['mean_f1']:.3f}", flush=True)
(HERE.parent / "report" / "sed2012_events.json").write_text(json.dumps(R, indent=1, default=str))
print("saved report/sed2012_events.json")

# ---------------------------------------------------------------- D. per event type, and a time-only fallback
from math import asin, cos, radians, sin, sqrt
from sklearn.cluster import DBSCAN


def hav(a, b):
    la1, lo1, la2, lo2 = map(radians, (*a, *b)); x = sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * asin(sqrt(x))


def run_fallback(recs, geo=1.0, hrs=3.0):
    """Joint distance when both photos have GPS, time-only distance otherwise (proposed fallback)."""
    n = len(recs); M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dt = abs((recs[i]["timestamp"] - recs[j]["timestamp"]).total_seconds()) / 3600 / hrs
            if recs[i]["lat"] is not None and recs[j]["lat"] is not None:
                d = sqrt((hav((recs[i]["lat"], recs[i]["lon"]), (recs[j]["lat"], recs[j]["lon"])) / geo) ** 2 + dt ** 2)
            else:
                d = dt
            M[i, j] = M[j, i] = d
    lab = DBSCAN(eps=1.0, min_samples=2, metric="precomputed").fit(M).labels_
    out, nxt = [], -2
    for l in lab:
        out.append(nxt if l == -1 else int(l)); nxt -= (l == -1)
    return [r["truth"] for r in recs], out


def score_fn(collections, fn):
    TP = FP = FN = 0; f1s = []
    for recs in collections:
        if len(recs) < 2:
            continue
        tr, lab = fn(recs); tp, fp, fn_ = prf(tr, lab); TP += tp; FP += fp; FN += fn_
        p = tp / (tp + fp) if tp + fp else 1.0; r = tp / (tp + fn_) if tp + fn_ else 1.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    P = TP / (TP + FP) if TP + FP else 1.0; Rc = TP / (TP + FN) if TP + FN else 1.0
    return dict(collections=len(f1s), pooled_precision=P, pooled_recall=Rc, pooled_f1=2 * P * Rc / (P + Rc), mean_f1=float(np.mean(f1s)))


R["D_fallback_all_photos_multi_event"] = score_fn(multi_all, run_fallback)
R["D_fallback_all_photos_all"] = score_fn(cols, run_fallback)
# event duration per type (hours, from dateTaken of labelled photos)
dur = defaultdict(list); byev = defaultdict(list)
for m in meta.values():
    if m["timestamp"]:
        byev[m["truth"]].append(m["timestamp"])
for e, ts in byev.items():
    dur[e.split("_")[0]].append((max(ts) - min(ts)).total_seconds() / 3600)
R["event_span_hours_median_by_type"] = {({"0": "soccer", "1": "indignados", "2": "technical"})[k]: float(np.median(v)) for k, v in dur.items()}
for t in ("0", "1", "2"):
    R[f"A_gps_only_type_{t}"] = score([[r for r in c if r["truth"].startswith(t + "_")] for c in cols])
print(json.dumps({k: R[k] for k in R if k.startswith(("D_", "event_span", "A_gps_only_type"))}, indent=1))
(HERE.parent / "report" / "sed2012_events.json").write_text(json.dumps(R, indent=1, default=str))
