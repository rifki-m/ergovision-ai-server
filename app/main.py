"""ErgoVision AI - FastAPI Web & Inference Server untuk Ubuntu VirtualBox."""
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.inference import ErgoVisionEngine

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = BASE_DIR / "models" / "small640.pt"
DEMO_VIDEO_PATH = BASE_DIR / "samples" / "demo_posture.mp4"
OUTPUTS_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "app" / "static"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="ErgoVision AI Server",
    description="Server pemantauan postur duduk berbasis YOLOv5s untuk Smart Workspace.",
    version="1.0.0",
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

engine: ErgoVisionEngine = None  # type: ignore


@app.on_event("startup")
def startup_event():
    global engine
    engine = ErgoVisionEngine(WEIGHTS_PATH)


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {"status": "ok", "model": engine.info()}


@app.post("/api/predict-frame")
async def predict_frame(
    frame: UploadFile = File(...),
    conf: float = Form(0.50),
    use_clahe: bool = Form(False),
):
    data = await frame.read()
    try:
        return engine.predict_frame_bytes(data, conf=conf, use_clahe=use_clahe)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/stream")
def stream_ip_camera(
    source: str = Query(..., description="URL MJPEG/RTSP, misal http://192.168.43.1:8080/video"),
    conf: float = Query(0.50),
    bad_seconds: float = Query(2.0),
    use_clahe: bool = Query(False),
):
    if not (source.startswith("http://") or source.startswith("https://") or source.startswith("rtsp://")):
        raise HTTPException(status_code=400, detail="URL stream harus diawali http://, https://, atau rtsp://")
    return StreamingResponse(
        engine.mjpeg_stream_generator(source, conf=conf, bad_seconds=bad_seconds, use_clahe=use_clahe),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/analyze")
async def analyze_upload(
    file: UploadFile = File(...),
    conf: float = Form(0.50),
    frame_stride: int = Form(2),
    bad_seconds: float = Form(2.0),
    use_clahe: bool = Form(False),
):
    suffix = Path(file.filename or "upload.mp4").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail="Format video tidak didukung. Gunakan MP4/AVI/MOV/MKV/WEBM.")

    job_id = uuid.uuid4().hex[:10]
    job_dir = OUTPUTS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / f"input{suffix}"

    with input_path.open("wb") as buf:
        shutil.copyfileobj(file.file, buf)

    try:
        result = engine.analyze_video(
            video_path=input_path,
            out_dir=job_dir,
            conf=conf,
            frame_stride=frame_stride,
            bad_seconds=bad_seconds,
            use_clahe=use_clahe,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return _attach_urls(job_id, result)


@app.post("/api/demo")
def analyze_demo(
    conf: float = Form(0.50),
    frame_stride: int = Form(2),
    bad_seconds: float = Form(2.0),
    use_clahe: bool = Form(False),
):
    if not DEMO_VIDEO_PATH.exists():
        raise HTTPException(status_code=404, detail="Video demo tidak ditemukan di server.")

    job_id = f"demo_{uuid.uuid4().hex[:6]}"
    job_dir = OUTPUTS_DIR / job_id
    try:
        result = engine.analyze_video(
            video_path=DEMO_VIDEO_PATH,
            out_dir=job_dir,
            conf=conf,
            frame_stride=frame_stride,
            bad_seconds=bad_seconds,
            use_clahe=use_clahe,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return _attach_urls(job_id, result)


@app.get("/api/download/{job_id}/{filename}")
def download_artifact(job_id: str, filename: str):
    allowed = {"annotated.mp4", "detections.csv", "summary.json"}
    if filename not in allowed:
        raise HTTPException(status_code=400, detail="File tidak diizinkan.")
    target = OUTPUTS_DIR / job_id / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="File tidak ditemukan.")
    return FileResponse(str(target), filename=f"ergovision_{job_id}_{filename}")


def _attach_urls(job_id: str, result: dict) -> dict:
    result["job_id"] = job_id
    result["video_url"] = f"/outputs/{job_id}/annotated.mp4"
    result["csv_url"] = f"/api/download/{job_id}/detections.csv"
    result["json_url"] = f"/api/download/{job_id}/summary.json"
    result["good_img_url"] = f"/outputs/{job_id}/best_good.jpg" if result["samples"]["sitting_good"] else None
    result["bad_img_url"] = f"/outputs/{job_id}/best_bad.jpg" if result["samples"]["sitting_bad"] else None
    return result
