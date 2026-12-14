"""
Grouping threshold chosen on a separate validation split (reviewer point: the 0.45 threshold was picked on the
same held-out identities used for reporting).

Each held-out set (CelebA adults, AgeDB cross-age, YLFW children) is split by identity into two seeded halves.
The threshold is chosen on one half and scored on the other, then the halves swap (2-fold). Selection rule
(precision-first, as for the deployed model): the largest threshold whose mean grouping precision over the three
validation halves is >= 0.95. Also reports the fixed 0.45 on the same test halves for comparison.

Output: report/threshold_validation.json
Usage: python src/eval_threshold_validation.py
"""
import csv, json, os, random, sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from face_data import RAW, REPO_ROOT, cached_crop, plain, scan_agedb, scan_ylfw, split_agedb, split_ylfw

dev = torch.device("cpu")
GRID = [round(x, 3) for x in np.arange(0.20, 0.701, 0.025)]
MODELS = [("Pretrained, standardised", None, True), ("v3 (deployed)", "checkpoints/face_embedding_v3.pt", False)]

mt = MTCNN(image_size=160, margin=14, device=dev, post_process=False)
by = {}
with open(RAW / "celeba_holdout" / "manifest.csv") as f:
    for row in csv.DictReader(f):
        by.setdefault(row["celeb_id"], []).append(RAW / "celeba_holdout" / row["path"])
ce_c, ce_l = [], []
for n, (ident, ps) in enumerate(sorted(by.items())):
    for p in ps[:8]:
        ce_c.append(cached_crop(mt, p)); ce_l.append(n)
_, held = split_agedb(scan_agedb())
ag_c, ag_l = [], []
for n, ident in enumerate(sorted(i for i, v in held.items() if len(v) >= 5)):
    photos = sorted(held[ident], key=lambda x: x[1])
    idx = sorted(set(np.linspace(0, len(photos) - 1, min(8, len(photos))).round().astype(int)))
    for i in idx:
        ag_c.append(cached_crop(mt, photos[i][0])); ag_l.append(n)
_, held_y = split_ylfw(scan_ylfw())
yl_c, yl_l = [], []
for n, (ident, files) in enumerate(sorted(held_y.items())):
    for p in files[:6]:
        yl_c.append(cached_crop(mt, p)); yl_l.append(n)
SETS = {"CelebA adults": (ce_c, ce_l), "AgeDB cross-age": (ag_c, ag_l), "YLFW children": (yl_c, yl_l)}


def split_ids(labels, seed):
    ids = sorted(set(labels)); random.Random(seed).shuffle(ids)
    return set(ids[: len(ids) // 2]), set(ids[len(ids) // 2:])


def group(E, labels, thr):
    lab = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, metric="cosine", linkage="average").fit(E).labels_
    t = np.asarray(labels); st = t[:, None] == t[None, :]; sp = lab[:, None] == lab[None, :]
    iu = np.triu_indices(len(t), 1); a, b = st[iu], sp[iu]
    tp = int((a & b).sum()); fp = int((~a & b).sum()); fn = int((a & ~b).sum())
    return dict(precision=tp / (tp + fp) if tp + fp else 1.0, recall=tp / (tp + fn) if tp + fn else 1.0,
                ari=float(adjusted_rand_score(labels, lab)))


R = {"grid": GRID, "rule": "largest threshold with mean validation precision >= 0.95", "models": {}}
for mname, path, std in MODELS:
    m = InceptionResnetV1(pretrained="vggface2", classify=False).to(dev)
    if path:
        m.load_state_dict(torch.load(REPO_ROOT / path, map_location=dev)["model_state_dict"])
    m.eval()
    E = {}
    with torch.no_grad():
        for k, (cs, _) in SETS.items():
            t = [plain(c) for c in cs]
            if std:
                t = [(x - 127.5) / 128.0 for x in t]
            E[k] = torch.cat([m(torch.stack(t[i:i + 64])) for i in range(0, len(t), 64)]).numpy()
    folds = []
    for fold in (0, 1):
        sub = {}
        for si, (k, (_, labels)) in enumerate(SETS.items()):
            A, B = split_ids(labels, 100 + si)
            val, test = (A, B) if fold == 0 else (B, A)
            lab = np.asarray(labels)
            sub[k] = {part: (E[k][np.isin(lab, list(ids))], lab[np.isin(lab, list(ids))]) for part, ids in (("val", val), ("test", test))}
        sweep = []
        for thr in GRID:
            ps = [group(*sub[k]["val"], thr)["precision"] for k in SETS]
            sweep.append((thr, float(np.mean(ps))))
        ok = [t for t, p in sweep if p >= 0.95]
        chosen = max(ok) if ok else min(GRID)
        test_chosen = {k: group(*sub[k]["test"], chosen) for k in SETS}
        test_045 = {k: group(*sub[k]["test"], 0.45) for k in SETS}
        folds.append(dict(fold=fold, chosen=chosen, val_sweep=sweep, test_at_chosen=test_chosen, test_at_045=test_045))
        print(mname, "fold", fold, "chosen", chosen, {k: {x: round(v[x], 3) for x in v} for k, v in test_chosen.items()}, flush=True)
    R["models"][mname] = folds

out = REPO_ROOT / "report" / "threshold_validation.json"
out.write_text(json.dumps(R, indent=1))
print("saved", out)
