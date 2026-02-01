from flask import Flask, request, jsonify, Response, send_file, render_template
import time

from core.config import *
from core.video_processor import VideoProcessor

app = Flask(__name__)
processor = VideoProcessor()


@app.post("/upload")
def upload():
    f = request.files.get("video")
    if not f:
        return jsonify(ok=False), 400

    path = UPLOAD_DIR / f"video_{int(time.time())}.mp4"
    f.save(path)

    # ⬇️ КАК БЫЛО: upload сразу запускает обработку
    processor.start_video(str(path))

    return jsonify(ok=True)


@app.post("/stop")
def stop():
    processor.stop()
    return jsonify(ok=True)


@app.get("/status")
def status():
    with processor.lock:
        s = processor.state
        return jsonify(
            running=s.running,
            frame_idx=s.frame_idx,
            L_count=s.L_count,
            R_count=s.R_count,
            total=s.L_count + s.R_count,
            L_state=s.L_state,
            R_state=s.R_state,
            fps=getattr(s, "fps", None),
            last_update_ts=getattr(s, "last_update_ts", None),
        )


@app.get("/video_feed")
def video_feed():
    def gen():
        while True:
            with processor.lock:
                jpg = processor.state.last_jpeg
                running = processor.state.running

            if jpg:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" +
                    jpg +
                    b"\r\n"
                )

            if not running:
                time.sleep(0.2)

    return Response(
        gen(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/download_csv")
def download_csv():
    return send_file(EVENTS_CSV, as_attachment=True)


@app.get("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    app.run("127.0.0.1", 8030, threaded=True)

