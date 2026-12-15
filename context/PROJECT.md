# MemoryShards: Reconstructing Personal Photo Timelines

## Problem

Personal photos end up scattered across phones, chats and cloud folders, often
with their metadata stripped. MemoryShards takes a pile of photos and rebuilds
a chronological timeline of events: when and where each event happened, a
short description of it, and who appears in it.

```
10 June, 10:30 AM  Marine Drive, Mumbai     "a view of the sea and the city"   2 people
          2:00 PM  Colaba, Mumbai           "a plate of food on a table"       3 people
```

## Team

- Deep Learning project: Harsh Salunkhe, Dharna Sharma, Fatima Hasan
- Reused for Cloud Computing (AWS deployment) and the ICMCSI 2027 paper: Harsh Salunkhe, Dharna Sharma, Rafin Uzzaman

## Approach

1. **Metadata extraction** (`extract_metadata.py`): EXIF capture time and GPS.
2. **Place names** (`places.py`): offline reverse geocoding to the nearest town.
3. **Event clustering** (`cluster_events.py`): DBSCAN on a joint distance
   D = sqrt((d / 1 km)^2 + (dt / 3 h)^2), eps 1, min_samples 2. When either
   photo of a pair has no GPS the distance uses time only. Photos with no
   capture time become undated single-photo events.
4. **Captioning** (`caption_events.py`): pretrained BLIP base on the first
   photo of each event (inference only).
5. **People** (`recognize_people.py`): MTCNN face detection, FaceNet
   (VGGFace2 weights) with a fine-tuned embedding head (v3), grouped by
   average-linkage clustering at cosine distance 0.45.
6. **Timeline** (`build_timeline.py`): merges events, captions and people into
   one ordered timeline; `timeline_video.py` renders it as an MP4 slideshow.

### The trained component

The face model is fine-tuned with a hardest-negative triplet loss
(`train_face_v2.py`, notebook in `notebooks/`) on CelebA adults, AgeDB
(same person across decades), YLFW (identity-labelled children) and UTKFace
children and elderly, with blur, low-resolution, JPEG and low-light
degradations. A correctly standardised pretrained FaceNet matches it on
adults and across ages; the gain is grouping children at one shared threshold.

## Data

- **Timeline tests:** geotagged Wikimedia Commons photos (CC-licensed),
  synthetic labelled trips, and the SED 2012 Flickr event set.
- **Face model:** CelebA, AgeDB, YLFW, UTKFace (research use only, never
  redistributed; `data/` and `checkpoints/` are gitignored).
- **Privacy:** face results on the team's own photos are shown live only,
  never published or committed.
