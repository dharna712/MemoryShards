"""
Backend for live UI integration: a small Flask API that wraps the
already-tested pipeline (Extract -> Cluster -> Caption, from
build_timeline.py) behind an HTTP endpoint the static site can call.

This is new surface area the static site didn't have before — it's the
piece that turns the site from "illustrative mockup" into "actually runs
the pipeline on whatever photos you upload."

Face recognition (Recognize) is not wired in here yet — see the note in
build_timeline.py. Can be added once the Colab-trained checkpoint exists,
without changing this endpoint's shape (just adds a 'people' field per
event).

Run locally:
    python src/api.py
Then POST photos (multipart, field name "photos") to
    http://localhost:5000/api/timeline
"""

import base64
import io
import os
import sys
import tempfile
import threading
from pathlib import Path

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")

from build_timeline import build_timeline
import recognize_people as _recognize
from recognize_people import recognize_people
from timeline_video import render_timeline_video

_models_ready = threading.Event()
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # reject oversized uploads (cloud hardening)
# The page may be served from another origin (or a public https site calling this
# localhost API), so allow cross-origin and Chrome's private-network preflight.
CORS(app, allow_private_network=True)

THUMBNAIL_SIZE = (240, 240)
MAX_THUMBNAILS_PER_EVENT = 8  # caps payload size for events with many photos


def thumbnail_base64(photo_path):
    img = Image.open(photo_path).convert("RGB")
    img.thumbnail(THUMBNAIL_SIZE, Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def event_to_json(event, photo_to_people):
    thumbnails = [thumbnail_base64(p) for p in event["photos"][:MAX_THUMBNAILS_PER_EVENT]]
    return {
        "start_time": event["start_time"].isoformat() if event["start_time"] else None,
        # %-d avoids a leading zero on the day; year included — the
        # original format silently dropped it, which is genuinely
        # confusing once photos span more than one year (this dataset
        # spans 2009-2019)
        "display_time": event["start_time"].strftime("%d %b %Y, %I:%M %p") if event["start_time"] else "Undated",
        "place": event["place"],
        "lat": event["lat"],
        "lon": event["lon"],
        "caption": event["caption"],
        "photo_count": event["photo_count"],
        "standalone": event["standalone"],
        "people": sorted({pid for p in event["photos"] for pid in photo_to_people.get(str(p), [])}),
        "filenames": [Path(p).name for p in event["photos"][:MAX_THUMBNAILS_PER_EVENT]],
        "thumbnail": thumbnails[0],
        "thumbnails": thumbnails,
        "more_photos_not_shown": max(0, event["photo_count"] - len(thumbnails)),
    }


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "face_model": _recognize.CHECKPOINT.name,
        "group_threshold": _recognize.DISTANCE_THRESHOLD,
        "models_ready": _models_ready.is_set(),
    })


# Load shedding (we have no load balancer on the single small instance): process one heavy
# upload at a time and cap photos per request, so concurrent users get a clear 503/413 and
# retry, instead of exhausting the 1 GB of RAM and crashing everyone's request.
_busy = threading.BoundedSemaphore(1)
MAX_PHOTOS_PER_REQUEST = int(os.environ.get("MS_MAX_PHOTOS", "40"))


@app.post("/api/timeline")
def timeline():
    return _guarded(request.files.getlist("photos"), _timeline_job)


def _save_uploads(files, tmp_path):
    for f in files:
        if f.filename:
            # never trust the client's filename: keep only the base name, so "../../x" or an absolute path
            # cannot write outside the temporary directory (path traversal)
            name = Path(str(f.filename).replace("\\", "/")).name
            f.save(tmp_path / (name if name not in ("", ".", "..") else "photo"))


def _guarded(files, job):
    """Shared upload checks and load shedding for the heavy endpoints."""
    if not files:
        return jsonify({"error": "no photos uploaded (expected multipart field 'photos')"}), 400
    if len(files) > MAX_PHOTOS_PER_REQUEST:
        return jsonify({"error": f"too many photos in one upload (max {MAX_PHOTOS_PER_REQUEST})"}), 413
    if not _busy.acquire(blocking=False):
        resp = jsonify({"error": "The server is busy processing another upload. Please try again in a minute."})
        resp.status_code = 503
        resp.headers["Retry-After"] = "30"
        return resp
    try:
        return job(files)
    finally:
        _busy.release()


@app.post("/api/video")
def video():
    return _guarded(request.files.getlist("photos"), _video_job)


def _video_job(files):
    """Rebuilds the timeline from the uploaded photos and returns it as an MP4 slideshow."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        _save_uploads(files, tmp_path)
        online_places = request.form.get("online_places") == "1"
        events, skipped = build_timeline(tmp_path, caption=True, online_places=online_places)
        if not events:
            return jsonify({"error": "No usable photos — none of the uploaded files could be read.", "skipped": skipped}), 422
        out = tmp_path / "memoryshards_timeline.mp4"
        try:
            summary = render_timeline_video(events, out)
        except Exception as exc:
            print(f"[video] failed: {exc}")
            return jsonify({"error": f"Video export failed: {exc}"}), 500
        data = io.BytesIO(out.read_bytes())  # read before the temp dir is deleted
    resp = send_file(data, mimetype="video/mp4", as_attachment=True, download_name="memoryshards_timeline.mp4")
    resp.headers["X-Video-Seconds"] = str(summary["seconds"])
    resp.headers["Access-Control-Expose-Headers"] = "X-Video-Seconds"
    return resp


def _timeline_job(files):
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        _save_uploads(files, tmp_path)

        online_places = request.form.get("online_places") == "1"
        events, skipped = build_timeline(tmp_path, caption=True, online_places=online_places)

        if not events:
            return jsonify({
                "events": [],
                "skipped": skipped,
                "people": [],
                "message": "No usable photos — none of the uploaded files could be read.",
            })

        # Recognition is an enrichment: if it fails (missing checkpoint,
        # bad image) the timeline is still returned without people.
        try:
            people, photo_to_people = recognize_people([p for e in events for p in e["photos"]])
        except Exception as exc:
            print(f"[recognize] skipped: {exc}")
            people, photo_to_people = [], {}

        return jsonify({
            "events": [event_to_json(e, photo_to_people) for e in events],
            "skipped": skipped,
            "people": people,
        })


def _warm_models():
    # load the face and caption models at startup so the first upload isn't a 60s cold start
    try:
        import caption_events
        if _recognize.CHECKPOINT.exists():
            _recognize._load_models()
        caption_events._load_model()
    except Exception as exc:
        print(f"[warmup] skipped: {exc}")
    finally:
        _models_ready.set()


if __name__ != "__main__" and __import__("os").environ.get("MS_WARM") == "1":
    threading.Thread(target=_warm_models, daemon=True).start()  # under gunicorn

if __name__ == "__main__":
    threading.Thread(target=_warm_models, daemon=True).start()
    # debug=True's file-watching reloader was falsely detecting changes in
    # torch/stdlib files mid-request on this machine and restarting the
    # server, killing in-flight requests — not needed for local testing,
    # and production (gunicorn) doesn't use this reloader at all
    app.run(debug=False, port=int(__import__('os').environ.get('PORT', 5000)))
