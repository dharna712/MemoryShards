"""
Event clustering when part of the photos have no EXIF time/GPS (reviewer point: separate results for photos with
missing metadata).

Uses the same seeded synthetic trips as evaluate_events.py. A fraction f of photos in each trip (seeded) loses its
metadata; as in build_timeline, such a photo is not clustered and becomes its own undated event. Scored by
pairwise precision / recall / F1 over ALL photos (with and without metadata) against the true events, plus the
same scores over the photos that kept their metadata only. Defaults 1 km / 3 h.

Output: report/missing_exif_eval.json
Usage: python src/eval_missing_exif.py
"""
import json, random, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
src = (HERE / "evaluate_events.py").read_text(encoding="utf-8")
exec(src[: src.index("SCN = [")])   # photos(), offset(), make(), cluster_events

SCN = ["typical_day", "same_place_days", "same_time_places", "back_to_back_hard", "long_event"]
SEED = {"typical_day": 1, "same_place_days": 2, "same_time_places": 3, "back_to_back_hard": 4, "long_event": 5}
N = 200
FRACS = [0.0, 0.1, 0.25, 0.5]


def prf(tr, pr):
    tr, pr = np.asarray(tr), np.asarray(pr)
    if len(tr) < 2:
        return 1.0, 1.0, 1.0
    st = tr[:, None] == tr[None, :]; sp = pr[:, None] == pr[None, :]; iu = np.triu_indices(len(tr), 1)
    t, p = st[iu], sp[iu]; tp = int((t & p).sum()); fp = int((~t & p).sum()); fn = int((t & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 1.0; rec = tp / (tp + fn) if tp + fn else 1.0
    return prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


res = {}
for f in FRACS:
    res[str(f)] = {}
    for s in SCN:
        rng = random.Random(SEED[s]); drop_rng = random.Random(1000 + SEED[s])
        allm, keptm, gpsm = [], [], []
        for _ in range(N):
            recs, _ = make(s, rng)
            miss = [drop_rng.random() < f for _ in recs]
            kept = [dict(r) for r, m in zip(recs, miss) if not m]
            lab_kept, nxt = [], -2
            if len(kept) >= 1:
                out = cluster_events(kept, geo_scale_km=1.0, time_scale_hours=3.0)
                for r in out:
                    if r["cluster"] == -1:
                        lab_kept.append(nxt); nxt -= 1
                    else:
                        lab_kept.append(r["cluster"])
                tr_kept = [r["truth"] for r in out]
            else:
                tr_kept = []
            tr_all = tr_kept + [r["truth"] for r, m in zip(recs, miss) if m]
            pr_all = lab_kept + list(range(nxt, nxt - sum(miss), -1))
            allm.append(prf(tr_all, pr_all)); keptm.append(prf(tr_kept, lab_kept))
            # GPS lost but capture time kept: the time-only fallback of cluster_events
            g = [dict(r, lat=None, lon=None) if m else dict(r) for r, m in zip(recs, miss)]
            out, labg, nx = cluster_events(g, geo_scale_km=1.0, time_scale_hours=3.0), [], -2
            for r in out:
                if r["cluster"] == -1:
                    labg.append(nx); nx -= 1
                else:
                    labg.append(r["cluster"])
            gpsm.append(prf([r["truth"] for r in out], labg))
        a, k, g = np.array(allm), np.array(keptm), np.array(gpsm)
        res[str(f)][s] = dict(all_precision=float(a[:, 0].mean()), all_recall=float(a[:, 1].mean()), all_f1=float(a[:, 2].mean()),
                              kept_precision=float(k[:, 0].mean()), kept_recall=float(k[:, 1].mean()), kept_f1=float(k[:, 2].mean()),
                              gpsonly_lost_precision=float(g[:, 0].mean()), gpsonly_lost_recall=float(g[:, 1].mean()), gpsonly_lost_f1=float(g[:, 2].mean()))
    mf = np.mean([res[str(f)][s]["all_f1"] for s in SCN]); mk = np.mean([res[str(f)][s]["kept_f1"] for s in SCN])
    mg = np.mean([res[str(f)][s]["gpsonly_lost_f1"] for s in SCN]); mgp = np.mean([res[str(f)][s]["gpsonly_lost_precision"] for s in SCN])
    res[str(f)]["mean_all_f1"] = float(mf); res[str(f)]["mean_kept_f1"] = float(mk); res[str(f)]["mean_gps_lost_f1"] = float(mg); res[str(f)]["mean_gps_lost_precision"] = float(mgp)
    print(f"   GPS lost, time kept: mean F1 {mg:.3f} precision {mgp:.3f}")
    print(f"missing {int(f*100):3d}%  mean F1 all photos {mf:.3f}  | photos with EXIF only {mk:.3f}  | "
          + "  ".join(f"{s}:{res[str(f)][s]['all_f1']:.3f}/R{res[str(f)][s]['all_recall']:.3f}" for s in SCN), flush=True)

(HERE.parent / "report" / "missing_exif_eval.json").write_text(json.dumps(res, indent=1))
print("saved report/missing_exif_eval.json")
