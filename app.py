from flask import Flask, render_template, Response, request, jsonify, send_file
from pathlib import Path
import time, uuid, json

from core.video_processor import VideoProcessor
from core import config

app = Flask(__name__, template_folder="templates", static_folder="static")
vp = VideoProcessor()

UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/upload")
def upload():
    f = request.files.get("video")
    if not f:
        return jsonify({"ok": False, "error": "no video"}), 400

    suffix = Path(f.filename).suffix or ".mp4"
    path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    f.save(path)

    mc = request.form.get("machine_count")
    bboxes = request.form.get("bboxes")

    machine_count = int(mc) if mc else None
    boxes = json.loads(bboxes) if bboxes else None

    vp.start(str(path), machine_count=machine_count, bboxes=boxes)
    return jsonify({"ok": True, "video_path": str(path)})


@app.post("/set_config")
def set_config():
    data = request.get_json(force=True, silent=True) or {}
    vp.configure(machine_count=data.get("machine_count"), bboxes=data.get("bboxes"))
    return jsonify({"ok": True})


@app.post("/stop")
def stop():
    vp.stop()
    return jsonify({"ok": True})


@app.get("/status")
def status():
    return jsonify(vp.status())


@app.get("/download_csv")
def download_csv():
    p = config.EVENTS_CSV_PATH
    if not p.exists():
        return ("CSV not found", 404)
    return send_file(p, mimetype="text/csv", as_attachment=False, download_name="events.csv")


def mjpeg_gen():
    while True:
        frame = vp.get_jpeg()
        if frame:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n"
                   b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n" +
                   frame + b"\r\n")
        time.sleep(config.MJPEG_SLEEP_S)


@app.get("/video_feed")
def video_feed():
    return Response(mjpeg_gen(),
                    mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8049, debug=False, threaded=True)

