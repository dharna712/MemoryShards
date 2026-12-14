"""
Score extra checkpoints with exactly the pairs, degradations and grouping of report_eval.py (no figures).
Usage: python src/eval_checkpoints.py OUT.json name=path [name=path ...]   (path "std" = standardised pretrained)
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "report_eval.py").read_text(encoding="utf-8")
exec(src[: src.index('R = {"verification"')])

out = Path(sys.argv[1]); models = [a.split("=", 1) for a in sys.argv[2:]]
R = {"verification": {}, "clustering": {}}
for mname, path in models:
    std = path == "std"
    m = load_model(None if std else path)
    E = {k: embed(m, [plain(c) for c in SETS[k][0]], std) for k in SETS}
    Ed = {k: embed(m, DEG[k], std) for k in DEG}
    R["verification"][mname] = {}
    for pk, (pos, neg) in PAIRS.items():
        base = BASE.get(pk, pk); deg = Ed[base] if pk in BASE else None
        R["verification"][mname][pk] = verification_metrics(dist_pairs(E[base], deg, pos), dist_pairs(E[base], deg, neg))[0]
    R["clustering"][mname] = {k: cluster(E[k], SETS[k][1], THR) for k in SETS}
    for pk, v in R["verification"][mname].items():
        print(mname, pk, f"best {v['best_acc']*100:.1f} auc {v['auc']:.3f}", flush=True)
    for k, v in R["clustering"][mname].items():
        print(mname, k, f"P {v['precision']:.3f} R {v['recall']:.3f} ARI {v['ari']:.3f}", flush=True)
out.write_text(json.dumps(R, indent=1)); print("saved", out)
