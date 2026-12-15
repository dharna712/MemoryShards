# MemoryShards

Turn a pile of scattered photos into a timeline of events: when and where each
event happened, a one-line description, and who was there.

**Live site:** https://memoryshards.onrender.com (landing page; the demo needs the API running locally, see below)

## How it works

```
photos ──> EXIF time + GPS ──> event clustering ──> captions ──> faces ──> timeline (+ MP4 export)
```

| Stage | What it does | Code |
|---|---|---|
| Extract | Reads capture time and GPS from EXIF | `src/extract_metadata.py` |
| Place | Offline reverse geocoding to the nearest town | `src/places.py` |
| Cluster | DBSCAN on a joint distance of 1 km / 3 h; time only when GPS is missing; photos without a time become undated events | `src/cluster_events.py` |
| Caption | BLIP base describes the first photo of each event | `src/caption_events.py` |
| People | MTCNN finds faces, a fine-tuned FaceNet embeds them, average-linkage clustering (cosine 0.45) groups the same person | `src/recognize_people.py` |
| Timeline | Merges everything into one ordered timeline | `src/build_timeline.py` |
| Video | Renders the timeline as a 1280×720 MP4 slideshow | `src/timeline_video.py` |

The face model is the part we trained ourselves: a FaceNet (VGGFace2) trunk with
a fine-tuned embedding head, trained with a hardest-negative triplet loss on
CelebA, AgeDB, YLFW and UTKFace (`src/train_face_v2.py`,
`notebooks/train_face_recognizer.ipynb`).

## Results

| Test | Result |
|---|---|
| Event clustering, 1,000 synthetic labelled trips | mean pairwise F1 0.975 |
| Event clustering, real Flickr events (SED 2012, 103 geotagged collections) | precision 0.996, recall 0.66 |
| Face verification, held-out CelebA adults | 92.1% (pretrained, correctly scaled: 93.6%) |
| Grouping held-out children at one threshold | precision 0.81 ± 0.07 (pretrained: 0.10) |
| CPU time per photo | about 1.35 s |

Fine-tuning does not beat a correctly scaled pretrained model on adults; what
it buys is grouping children reliably at the same threshold as adults. Full
numbers and limits are in [`context/STATUS.md`](context/STATUS.md).

## Setup

Python 3.11+ and [ffmpeg](https://ffmpeg.org/) on PATH (for video export).

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install --no-deps facenet-pytorch==2.6.0
```

Place the trained face model at `checkpoints/face_embedding_head.pt` (not in the
repo). Without it the People stage is skipped and the rest still runs.

## Run

```bash
cd src && python api.py                 # API on http://localhost:5000
cd web && python -m http.server 8080    # open http://localhost:8080/try.html
```

`try.html` calls `http://localhost:5000` by default; add `?api=<url>` to use
another backend.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Model status |
| `POST /api/timeline` | Photos in, timeline JSON out |
| `POST /api/video` | Photos in, MP4 out |

Limits: 40 photos and 200 MB per request, one job at a time.

## Tests

```bash
cd src
python test_pipeline_e2e.py        # end-to-end, needs the API running
python test_filename_traversal.py  # upload filename safety
python evaluate_events.py          # synthetic event clustering benchmark
```

## Repository layout

```
src/        pipeline, API, training, evaluation and test scripts
web/        landing page, demo page, sample photos, media
notebooks/  face-model training notebook
tools/      scripts that render the site's videos and assets
context/    project overview, status and report notes
```

## Data and privacy

Training and evaluation datasets (CelebA, AgeDB, YLFW, UTKFace, SED 2012) are
used for research only and are not redistributed. Uploaded photos are processed
in a temporary folder and deleted after each request.

## Team

- **Deep Learning project:** Harsh Salunkhe, Dharna Sharma, Fatima Hasan
- **Cloud Computing project and research paper (ICMCSI 2027):** Harsh Salunkhe, Dharna Sharma, Rafin Uzzaman
