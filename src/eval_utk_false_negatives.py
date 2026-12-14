"""
How many false-negative pairs does the UTKFace pseudo-identity scheme create? (reviewer point)

UTKFace has no identity labels; every training image is its own label, so two images of the same real person
in one batch become a false negative. We estimate how many same-person pairs exist among the UTKFace training
images with the standardised pretrained FaceNet: a pair is counted as the same person when its cosine distance is
below the 0.1% false-match quantile measured on known-different AgeDB identities (same rule as
eval_identity_overlap.py), and as a near-duplicate image when below 0.05. From the pair rate we compute the
expected number of same-person pairs per training batch under the v3 sampling mix.

Output: report/utk_false_negatives.json
"""
import json, os, sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

from face_data import RAW, REPO_ROOT, cached_crop, plain, scan_agedb, split_agedb

dev = torch.device("cpu")
mt = MTCNN(image_size=160, margin=14, device=dev, post_process=False)
m = InceptionResnetV1(pretrained="vggface2", classify=False).to(dev).eval()


@torch.no_grad()
def emb(crops):
    t = [(plain(c) - 127.5) / 128.0 for c in crops]
    E = torch.cat([m(torch.stack(t[i:i + 64])) for i in range(0, len(t), 64)]).numpy()
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def utk(kind, holdout):
    files = sorted((RAW / "utkface" / kind).glob("*.jpg"), key=lambda p: int(p.stem.split("_")[0]))[:-holdout]
    return [c for c in (cached_crop(mt, p) for p in files) if c is not None]


ov = REPO_ROOT / "report" / "identity_overlap.json"
TAU = json.loads(ov.read_text())["match_threshold"] if ov.exists() else None
if TAU is None:
    tr, _ = split_agedb(scan_agedb())
    cents = []
    for ident in sorted(tr):
        cs = [cached_crop(mt, p) for p, _ in tr[ident][:4]]
        E = emb([c for c in cs if c is not None]); v = E.mean(0); cents.append(v / np.linalg.norm(v))
    C = np.stack(cents); TAU = float(np.quantile((1 - C @ C.T)[np.triu_indices(len(C), 1)], 0.001))

# image-level threshold: single images are noisier than centroids, so use the 0.1% quantile of single-image
# distances between different AgeDB identities
tr, _ = split_agedb(scan_agedb())
ids = sorted(tr)[:200]
imgs, lab = [], []
for n, ident in enumerate(ids):
    for p, _ in tr[ident][:3]:
        c = cached_crop(mt, p)
        if c is not None:
            imgs.append(c); lab.append(n)
E = emb(imgs); lab = np.array(lab)
D = 1 - E @ E.T; iu = np.triu_indices(len(E), 1)
diff = D[iu][(lab[:, None] != lab[None, :])[iu]]
same = D[iu][(lab[:, None] == lab[None, :])[iu]]
TAU_IMG = float(np.quantile(diff, 0.001))
R = {"tau_image": TAU_IMG, "same_person_recall_at_tau": float(np.mean(same < TAU_IMG))}
for kind, hold, share in (("kid", 200, 0.15), ("old", 100, 0.05)):
    U = emb(utk(kind, hold)); n = len(U)
    Du = (1 - U @ U.T)[np.triu_indices(n, 1)]
    flagged = int((Du < TAU_IMG).sum()); dup = int((Du < 0.05).sum())
    # expected false-match pairs among truly different people at TAU_IMG: 0.1% of pairs
    rate = flagged / len(Du); excess = max(0.0, rate - 0.001)
    # per batch: 64 images, share of this kind -> k images; expected same-person pairs = C(k,2) * excess
    k = 64 * share; per_batch = k * (k - 1) / 2 * excess
    R[kind] = dict(images=n, pairs=len(Du), flagged_pairs=flagged, flagged_rate=rate, near_duplicate_pairs=dup,
                   excess_rate_over_false_match=excess, images_per_batch=k, expected_same_person_pairs_per_batch=per_batch,
                   expected_per_training_run=per_batch * 1280)
    print(kind, R[kind], flush=True)
(REPO_ROOT / "report" / "utk_false_negatives.json").write_text(json.dumps(R, indent=1))
print("saved", R["tau_image"], R["same_person_recall_at_tau"])
