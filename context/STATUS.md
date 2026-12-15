# Status

Current state of the project. The day-by-day log up to October 2026 is in the
git history of this file (before 15 Dec 2026).

## Where things stand (15 Dec 2026)

- **Pipeline:** EXIF time and GPS -> event clustering (DBSCAN, 1 km / 3 h,
  time-only fallback when GPS is missing; photos with no time become undated
  single-photo events) -> BLIP caption per event -> MTCNN + fine-tuned FaceNet
  (v3) grouped by average linkage at cosine distance 0.45 -> timeline.
- **Web app:** `web/index.html` (landing page) and `web/try.html` (upload photos,
  get the timeline, people and map; export the timeline as an MP4 slideshow).
  Static site live at https://memoryshards.onrender.com. The API is run
  locally (`src/api.py`); the AWS deployment from October has been torn down.
- **API:** `GET /api/health`, `POST /api/timeline`, `POST /api/video`.
  Upload limits: 200 MB per request, 40 photos, one heavy job at a time (503
  when busy); upload filenames are sanitised (path-traversal fix, Oct 2026).
- **Tests:** `src/test_pipeline_e2e.py` (14 checks incl. video export),
  `src/test_filename_traversal.py` (3 checks). All passed on 15 Dec 2026.
- **Paper:** accepted at ICMCSI 2027 (authors Dharna Sharma, Harsh Salunkhe,
  Rafin Uzzaman). Paper sources are kept outside the repo.

## Key results (held-out data; details in REPORT_NOTES.md)

| Measurement | Result |
|---|---|
| Event clustering, 1,000 synthetic labelled trips | mean pairwise F1 0.975 |
| Event clustering, SED 2012 real Flickr collections (103 geotagged) | precision 0.996, recall 0.66, F1 0.794 |
| Time-only fallback, all 7,779 SED photos | F1 0.045 -> 0.794 |
| Face verification, CelebA adults (1,598 pairs) | v3 92.1%, standardised pretrained 93.6% |
| Face verification, AgeDB cross-age (1,550 pairs) | v3 89.7%, standardised pretrained 89.8% |
| Grouping children at 0.45 (YLFW, 80 identities) | precision 0.81 ± 0.07 over 3 seeds vs 0.10 pretrained |
| CPU cost per photo | about 1.35 s (BLIP is 78%) |

Fine-tuning does not improve verification on adults or across ages; its value
is grouping children at one shared threshold.

## Known limits

- Captions are not benchmarked; messages and notes are not parsed.
- The same person decades apart is often split into two people.
- No time-zone handling; long events (festivals, multi-day trips) get split.
- Datasets (AgeDB, YLFW, UTKFace, CelebA) are research-use only and are not
  in the repo.

## Possible next steps

Cross-age merge pass, a second identity-labelled child set, caption
benchmark, parsing of messages and notes, time-zone correction.
