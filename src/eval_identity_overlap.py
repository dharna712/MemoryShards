"""
Identity-overlap check (reviewer point: identities of the evaluation sets may also appear in the VGGFace2
pretraining data or in another dataset used for fine-tuning).

1. Name match: AgeDB identities (names in folder names) against the VGGFace2 identity list
   (data/meta/vggface2_identity_meta.csv, the official identity_meta.csv). Names are normalised to lower-case letters.
2. Face match across datasets (no shared identity key): identity centroids from the standardised pretrained
   FaceNet. A cross-dataset identity pair is flagged as the same person when its centroid cosine distance is
   below the 0.1% false-match quantile of known-different AgeDB identity pairs.
   Checked: CelebA held-out vs AgeDB training, AgeDB held-out vs CelebA training, CelebA held-out vs AgeDB held-out.
3. Re-score: pair verification (best-threshold accuracy, AUC) and grouping at 0.45 of the standardised baseline
   and v3 on the AgeDB cross-age held-out set restricted to identities NOT in VGGFace2, and on the CelebA held-out
   set without flagged identities. Pairs are rebuilt with the report_eval recipe on the subset.

Output: report/identity_overlap.json
Usage: python src/eval_identity_overlap.py
"""
import csv, json, os, random, re, sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from face_data import RAW, REPO_ROOT, cached_crop, plain, scan_agedb, split_agedb

dev = torch.device("cpu")
norm = lambda s: re.sub(r"[^a-z]", "", s.lower())

# ---------------------------------------------------------------- 1. names
vgg = set()
with open(REPO_ROOT / "data" / "meta" / "vggface2_identity_meta.csv", encoding="utf-8", errors="ignore") as f:
    next(f)
    for line in f:
        parts = [x.strip().strip('"') for x in line.split(",")]
        if len(parts) >= 2:
            vgg.add(norm(parts[1]))
agedb = scan_agedb()
tr_ids, held = split_agedb(agedb)
held_eval = sorted(i for i, v in held.items() if len(v) >= 5)          # the 60 evaluated identities
name_of = lambda folder: folder.split("_", 2)[2]
in_vgg = {i: norm(name_of(i)) in vgg for i in agedb}
R = {"vggface2_identities": len(vgg),
     "agedb_all_in_vggface2": int(sum(in_vgg.values())), "agedb_all": len(agedb),
     "agedb_train_in_vggface2": int(sum(in_vgg[i] for i in tr_ids)), "agedb_train": len(tr_ids),
     "agedb_eval_in_vggface2": int(sum(in_vgg[i] for i in held_eval)), "agedb_eval": len(held_eval),
     "agedb_eval_overlap_names": [name_of(i) for i in held_eval if in_vgg[i]]}
print({k: v for k, v in R.items() if k != "agedb_eval_overlap_names"}, flush=True)

# ---------------------------------------------------------------- faces
mt = MTCNN(image_size=160, margin=14, device=dev, post_process=False)


def celeba(sub, per):
    by = {}
    with open(RAW / sub / "manifest.csv") as f:
        for row in csv.DictReader(f):
            by.setdefault(row["celeb_id"], []).append(RAW / sub / row["path"])
    out = {}
    for ident, ps in sorted(by.items()):
        cs = [c for c in (cached_crop(mt, p) for p in ps[:per]) if c is not None]
        if cs:
            out[ident] = cs
    return out


def agedb_crops(ids, per, spread=True):
    out = {}
    for ident in ids:
        photos = sorted(agedb[ident], key=lambda x: x[1])
        idx = sorted(set(np.linspace(0, len(photos) - 1, min(per, len(photos))).round().astype(int)))
        cs = [c for c in (cached_crop(mt, photos[i][0]) for i in idx) if c is not None]
        if cs:
            out[ident] = cs
    return out


print("[data] crops", flush=True)
CE_EVAL = celeba("celeba_holdout", 8)
CE_TRAIN = celeba("celeba_subset", 8)
AG_EVAL = agedb_crops(held_eval, 8)
AG_TRAIN = agedb_crops(sorted(tr_ids), 6)
print({k: len(v) for k, v in dict(ce_eval=CE_EVAL, ce_train=CE_TRAIN, ag_eval=AG_EVAL, ag_train=AG_TRAIN).items()}, flush=True)


def load(path):
    m = InceptionResnetV1(pretrained="vggface2", classify=False).to(dev)
    if path:
        m.load_state_dict(torch.load(REPO_ROOT / path, map_location=dev)["model_state_dict"])
    return m.eval()


@torch.no_grad()
def emb(m, crops, std):
    t = [plain(c) for c in crops]
    if std:
        t = [(x - 127.5) / 128.0 for x in t]
    return torch.cat([m(torch.stack(t[i:i + 64])) for i in range(0, len(t), 64)]).numpy()


base = load(None)
cent = lambda E: (lambda v: v / np.linalg.norm(v))(E.mean(0))
C = {}
for name, D in dict(ce_eval=CE_EVAL, ce_train=CE_TRAIN, ag_eval=AG_EVAL, ag_train=AG_TRAIN).items():
    C[name] = {i: cent(emb(base, cs, True)) for i, cs in D.items()}
    print("[emb]", name, flush=True)

# threshold from known-different AgeDB identity pairs (training identities are all different people)
agv = np.stack(list(C["ag_train"].values()))
dd = 1 - agv @ agv.T
diff = dd[np.triu_indices(len(agv), 1)]
TAU = float(np.quantile(diff, 0.001))
# same-person reference: split-half centroids of AgeDB eval identities
same = []
for i, cs in AG_EVAL.items():
    if len(cs) >= 4:
        E = emb(base, cs, True); h = len(E) // 2
        same.append(1 - float(cent(E[:h]) @ cent(E[h:])))
R["match_threshold"] = TAU
R["same_person_halfcentroid_dist_median"] = float(np.median(same))
R["same_person_below_threshold_frac"] = float(np.mean(np.array(same) < TAU))
print("tau", TAU, "same median", np.median(same), "same<tau", np.mean(np.array(same) < TAU), flush=True)


def cross(a, b):
    A, B = list(C[a]), list(C[b])
    M = 1 - np.stack([C[a][i] for i in A]) @ np.stack([C[b][j] for j in B]).T
    hits = [(A[x], B[y], float(M[x, y])) for x, y in zip(*np.where(M < TAU))]
    return hits, float(M.min())


R["face_match"] = {}
for a, b in (("ce_eval", "ag_train"), ("ag_eval", "ce_train"), ("ce_eval", "ag_eval")):
    hits, mn = cross(a, b)
    R["face_match"][f"{a}~{b}"] = dict(pairs_checked=len(C[a]) * len(C[b]), flagged=len(hits), min_dist=mn,
                                        flagged_ids=[[x, name_of(y) if y.startswith("id_") else y, d] for x, y, d in hits][:50])
    print(a, b, "flagged", len(hits), "min", round(mn, 3), flush=True)

# ---------------------------------------------------------------- 3. re-score on clean subsets
def pairs(labels, ages=None, min_gap=None, n=1500, seed=0):
    rng = random.Random(seed); N = len(labels)
    pos = [(i, j) for i in range(N) for j in range(i + 1, N) if labels[i] == labels[j] and (min_gap is None or abs(ages[i] - ages[j]) >= min_gap)]
    rng.shuffle(pos); pos = pos[:n]; neg = []
    while len(neg) < len(pos):
        i, j = rng.randrange(N), rng.randrange(N)
        if labels[i] != labels[j]:
            neg.append((i, j))
    return pos, neg


def verify(E, pos, neg):
    d = lambda ps: np.array([1 - float(E[i] @ E[j]) for i, j in ps])
    pd, nd = d(pos), d(neg); y = np.r_[np.ones(len(pd)), np.zeros(len(nd))]; s = -np.r_[pd, nd]
    ths = np.sort(np.r_[pd, nd]); acc = max(((pd < t).sum() + (nd >= t).sum()) / len(y) for t in ths)
    return dict(n=len(y), best_acc=float(acc), auc=float(roc_auc_score(y, s)))


def group(E, labels, thr=0.45):
    lab = AgglomerativeClustering(n_clusters=None, distance_threshold=thr, metric="cosine", linkage="average").fit(E).labels_
    t = np.asarray(labels); st = t[:, None] == t[None, :]; sp = lab[:, None] == lab[None, :]; iu = np.triu_indices(len(t), 1)
    a, b = st[iu], sp[iu]; tp = int((a & b).sum()); fp = int((~a & b).sum()); fn = int((a & ~b).sum())
    return dict(precision=tp / (tp + fp) if tp + fp else 1.0, recall=tp / (tp + fn), ari=float(adjusted_rand_score(labels, lab)))


flag_ce = {x for k, v in R["face_match"].items() if k.startswith("ce_eval") for x, _, _ in v["flagged_ids"]}
subsets = {}
for tag, ids in (("agedb_all60", held_eval), ("agedb_not_in_vggface2", [i for i in held_eval if not in_vgg[i]]),
                 ("agedb_in_vggface2", [i for i in held_eval if in_vgg[i]])):
    crops, labels, ages = [], [], []
    for n, ident in enumerate(ids):
        photos = sorted(held[ident], key=lambda x: x[1])
        idx = sorted(set(np.linspace(0, len(photos) - 1, min(8, len(photos))).round().astype(int)))
        for i in idx:
            crops.append(cached_crop(mt, photos[i][0])); labels.append(n); ages.append(photos[i][1])
    subsets[tag] = (crops, labels, pairs(labels, ages, 20))
ce_ids = sorted(CE_EVAL)
for tag, ids in (("celeba_all", ce_ids), ("celeba_without_flagged", [i for i in ce_ids if i not in flag_ce])):
    crops, labels = [], []
    for n, i in enumerate(ids):
        for c in CE_EVAL[i]:
            crops.append(c); labels.append(n)
    subsets[tag] = (crops, labels, pairs(labels))

R["rescore"] = {}
for mname, path, std in (("Pretrained, standardised", None, True), ("v3", "checkpoints/face_embedding_v3.pt", False)):
    m = base if path is None else load(path)
    R["rescore"][mname] = {}
    for tag, (crops, labels, (pos, neg)) in subsets.items():
        if len(set(labels)) < 3 or not pos:
            continue
        E = emb(m, crops, std)
        R["rescore"][mname][tag] = dict(ids=len(set(labels)), **verify(E, pos, neg), **{"group_" + k: v for k, v in group(E, labels).items()})
        print(mname, tag, {k: round(v, 3) if isinstance(v, float) else v for k, v in R["rescore"][mname][tag].items()}, flush=True)

(REPO_ROOT / "report" / "identity_overlap.json").write_text(json.dumps(R, indent=1))
print("saved report/identity_overlap.json")
