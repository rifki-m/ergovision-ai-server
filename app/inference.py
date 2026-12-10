"""ErgoVision AI - Modul inferensi YOLOv5s untuk server Ubuntu/CPU."""
import csv
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

# Kompatibilitas PyTorch >= 2.6 untuk bobot YOLOv5 upstream yang tepercaya
_orig_torch_load = torch.load
torch.load = lambda *args, **kwargs: _orig_torch_load(*args, **{**kwargs, "weights_only": False})

import yolov5  # noqa: E402

COLORS = {
    "sitting_good": (44, 160, 44),   # BGR hijau
    "sitting_bad": (40, 40, 225),    # BGR merah
}


def apply_clahe(frame_bgr: np.ndarray) -> np.ndarray:
    """Perbaikan kontras lokal (CLAHE) untuk antisipasi cahaya rendah / CCTV."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def draw_detection(frame: np.ndarray, det: Optional[Tuple[int, int, int, int, str, float]], alert_active: bool) -> np.ndarray:
    vis = frame.copy()
    if det is None:
        cv2.putText(vis, "No posture detected", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
    else:
        x1, y1, x2, y2, name, conf = det
        color = COLORS.get(name, (255, 160, 0))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y_top = max(0, y1 - th - 10)
        cv2.rectangle(vis, (x1, y_top), (x1 + tw + 8, y1), color, -1)
        cv2.putText(vis, label, (x1 + 4, max(th + 2, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if alert_active:
        h, w = vis.shape[:2]
        cv2.rectangle(vis, (0, h - 38), (w, h), (0, 0, 190), -1)
        cv2.putText(vis, "ALERT: Perbaiki posisi duduk!", (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return vis


def transcode_to_h264(src_mp4: Path, dst_mp4: Path) -> bool:
    """Konversi MP4 OpenCV (mp4v) ke H.264 agar bisa diputar langsung di browser."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg, "-y", "-i", str(src_mp4),
        "-c:v", "libx264", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(dst_mp4),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return res.returncode == 0 and dst_mp4.exists()


class ErgoVisionEngine:
    def __init__(self, weights_path: Path, conf: float = 0.50, iou: float = 0.50):
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Bobot model tidak ditemukan: {self.weights_path}")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        t0 = time.perf_counter()
        self.model = yolov5.load(str(self.weights_path), device=self.device)
        self.load_s = time.perf_counter() - t0

        self.model.conf = conf
        self.model.iou = iou
        self.model.max_det = 1
        self.model.agnostic = False
        self.model.multi_label = False

        self.names = dict(self.model.names)
        self.num_params = sum(p.numel() for p in self.model.parameters())

    def info(self) -> Dict[str, Any]:
        return {
            "weights": self.weights_path.name,
            "architecture": "YOLOv5s",
            "parameters": self.num_params,
            "classes": self.names,
            "conf_threshold": float(self.model.conf),
            "iou_threshold": float(self.model.iou),
            "max_det": int(self.model.max_det),
            "device": self.device,
            "model_load_s": round(self.load_s, 3),
            "env": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda": torch.cuda.is_available(),
                "os": platform.platform(),
                "cpu": platform.processor() or platform.machine(),
            },
        }

    def predict_frame_bytes(
        self,
        img_bytes: bytes,
        conf: float = 0.50,
        use_clahe: bool = False,
        imgsz: int = 640,
    ) -> Dict[str, Any]:
        """Inferensi 1 frame JPEG/PNG untuk mode live stream real-time."""
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Frame gambar tidak valid.")

        self.model.conf = float(conf)
        proc = apply_clahe(frame) if use_clahe else frame
        rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)

        t0 = time.perf_counter()
        res = self.model(rgb, size=imgsz)
        ms = (time.perf_counter() - t0) * 1000.0

        recs = res.pandas().xyxy[0].to_dict(orient="records")
        h, w = frame.shape[:2]
        if recs:
            r = recs[0]
            return {
                "detected": True,
                "class": str(r["name"]),
                "confidence": round(float(r["confidence"]), 4),
                "bbox": [int(r["xmin"]), int(r["ymin"]), int(r["xmax"]), int(r["ymax"])],
                "frame_size": [w, h],
                "latency_ms": round(ms, 2),
            }
        return {
            "detected": False,
            "class": "none",
            "confidence": 0.0,
            "bbox": None,
            "frame_size": [w, h],
            "latency_ms": round(ms, 2),
        }

    def mjpeg_stream_generator(
        self,
        source_url: str,
        conf: float = 0.50,
        bad_seconds: float = 2.0,
        use_clahe: bool = False,
        imgsz: int = 640,
    ):
        """Generator MJPEG live stream dari IP Webcam Android / RTSP CCTV."""
        self.model.conf = float(conf)
        cap = cv2.VideoCapture(source_url)
        if not cap.isOpened():
            raise ValueError(f"Gagal membuka stream: {source_url}")

        bad_start: Optional[float] = None
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                proc = apply_clahe(frame) if use_clahe else frame
                rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
                res = self.model(rgb, size=imgsz)
                recs = res.pandas().xyxy[0].to_dict(orient="records")

                det = None
                cls_name = "none"
                if recs:
                    r = recs[0]
                    cls_name = str(r["name"])
                    det = (int(r["xmin"]), int(r["ymin"]), int(r["xmax"]), int(r["ymax"]), cls_name, float(r["confidence"]))

                now = time.perf_counter()
                if cls_name == "sitting_bad":
                    if bad_start is None:
                        bad_start = now
                    alert_active = (now - bad_start) >= bad_seconds
                else:
                    bad_start = None
                    alert_active = False

                vis = draw_detection(proc, det, alert_active)
                ok_enc, jpg = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if not ok_enc:
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                )
        finally:
            cap.release()

    def analyze_video(
        self,
        video_path: Path,
        out_dir: Path,
        conf: float = 0.50,
        frame_stride: int = 2,
        bad_seconds: float = 2.0,
        use_clahe: bool = False,
        imgsz: int = 640,
    ) -> Dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.conf = float(conf)
        stride = max(1, int(frame_stride))

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Video tidak dapat dibuka: {video_path.name}")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        out_fps = max(1.0, src_fps / stride)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        raw_video_path = out_dir / "annotated_raw.mp4"
        web_video_path = out_dir / "annotated.mp4"
        vw = cv2.VideoWriter(str(raw_video_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))

        rows: List[Dict[str, Any]] = []
        recent_bad: List[int] = []
        win_size = max(3, int(round(out_fps * 0.5)))
        alert_needed_frames = max(1, int(round(bad_seconds * out_fps)))
        consecutive_bad = 0
        alert_active = False
        alert_timestamps: List[float] = []

        best_good: Tuple[float, Optional[np.ndarray], int] = (-1.0, None, -1)
        best_bad: Tuple[float, Optional[np.ndarray], int] = (-1.0, None, -1)

        src_idx = 0
        proc_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if src_idx % stride != 0:
                src_idx += 1
                continue

            proc_frame = apply_clahe(frame) if use_clahe else frame
            rgb = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB)

            t0 = time.perf_counter()
            res = self.model(rgb, size=imgsz)
            ms = (time.perf_counter() - t0) * 1000.0

            recs = res.pandas().xyxy[0].to_dict(orient="records")
            det = None
            cls_name = "none"
            det_conf = 0.0
            if recs:
                r = recs[0]
                cls_name = str(r["name"])
                det_conf = float(r["confidence"])
                det = (int(r["xmin"]), int(r["ymin"]), int(r["xmax"]), int(r["ymax"]), cls_name, det_conf)

            # Smoothing mayoritas + aturan durasi postur buruk
            is_bad = 1 if cls_name == "sitting_bad" else 0
            recent_bad.append(is_bad)
            if len(recent_bad) > win_size:
                recent_bad.pop(0)
            smooth_bad = (sum(recent_bad) / len(recent_bad)) > 0.5

            time_s = round(src_idx / src_fps, 2)
            if smooth_bad:
                consecutive_bad += 1
                if consecutive_bad == alert_needed_frames:
                    alert_active = True
                    alert_timestamps.append(time_s)
            else:
                consecutive_bad = 0
                alert_active = False

            vis = draw_detection(proc_frame, det, alert_active)
            vw.write(vis)

            if cls_name == "sitting_good" and det_conf > best_good[0]:
                best_good = (det_conf, vis.copy(), src_idx)
            elif cls_name == "sitting_bad" and det_conf > best_bad[0]:
                best_bad = (det_conf, vis.copy(), src_idx)

            rows.append({
                "frame": src_idx,
                "proc_index": proc_idx,
                "time_s": time_s,
                "class": cls_name,
                "confidence": round(det_conf, 4),
                "latency_ms": round(ms, 2),
                "alert": alert_active,
            })

            src_idx += 1
            proc_idx += 1

        cap.release()
        vw.release()

        if not rows:
            raise ValueError("Tidak ada frame yang berhasil dibaca dari video.")

        # Simpan contoh keyframe untuk tampilan cepat
        samples_saved: Dict[str, Optional[str]] = {"sitting_good": None, "sitting_bad": None}
        if best_good[1] is not None:
            cv2.imwrite(str(out_dir / "best_good.jpg"), best_good[1])
            samples_saved["sitting_good"] = "best_good.jpg"
        if best_bad[1] is not None:
            cv2.imwrite(str(out_dir / "best_bad.jpg"), best_bad[1])
            samples_saved["sitting_bad"] = "best_bad.jpg"

        # Transcode ke H.264 agar langsung bisa diputar di browser
        browser_playable = transcode_to_h264(raw_video_path, web_video_path)
        if browser_playable:
            raw_video_path.unlink(missing_ok=True)
        else:
            raw_video_path.replace(web_video_path)

        # Simpan CSV deteksi
        csv_path = out_dir / "detections.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["frame", "proc_index", "time_s", "class", "confidence", "latency_ms", "alert"])
            writer.writeheader()
            writer.writerows(rows)

        lat = np.array([r["latency_ms"] for r in rows], dtype=float)
        lat_warm = lat[1:] if len(lat) > 1 else lat
        cls_list = [r["class"] for r in rows]
        confs = [r["confidence"] for r in rows if r["class"] != "none"]

        summary: Dict[str, Any] = {
            "video_name": video_path.name,
            "resolution": f"{w}x{h}",
            "source_fps": round(src_fps, 2),
            "frame_stride": stride,
            "use_clahe": bool(use_clahe),
            "bad_seconds_threshold": float(bad_seconds),
            "total_source_frames": total_src_frames,
            "frames_processed": len(rows),
            "classes_count": {
                "sitting_good": cls_list.count("sitting_good"),
                "sitting_bad": cls_list.count("sitting_bad"),
                "none": cls_list.count("none"),
            },
            "detection_rate": round(float(np.mean([c != "none" for c in cls_list])), 4),
            "mean_conf": round(float(np.mean(confs)) if confs else 0.0, 4),
            "latency_ms_mean": round(float(lat_warm.mean()), 2),
            "latency_ms_p95": round(float(np.percentile(lat_warm, 95)), 2),
            "fps_cpu": round(float(1000.0 / lat_warm.mean()), 2) if lat_warm.mean() > 0 else 0.0,
            "alerts_count": len(alert_timestamps),
            "alert_timestamps_s": alert_timestamps,
            "browser_playable_video": browser_playable,
            "samples": samples_saved,
            "timeline": rows,
            "model_info": self.info(),
        }

        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
