"""Pipeline pengolahan citra OpenCV dan pengenalan tulisan tangan EasyOCR."""

from __future__ import annotations

import base64
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import easyocr
import easyocr.easyocr as easyocr_mod
import easyocr.utils as easyocr_utils
import numpy as np

from kamus_koreksi import get_correction_dictionary


NormalizedROI = Tuple[float, float, float, float]


@dataclass
class TextDetection:
    """Representasi satu segmen teks hasil deteksi OCR."""

    bbox: List[List[int]]
    text: str
    confidence: float
    min_x: int
    min_y: int
    max_x: int
    max_y: int
    center_y: float
    height: float
    line_index: int = 0


_beamsearch_patched = False
_beamsearch_patch_lock = threading.Lock()


def _install_safe_beamsearch_wrapper() -> None:
    """Memastikan ctcBeamSearch EasyOCR memakai float64 agar tidak overflow di NumPy 2.x."""
    global _beamsearch_patched
    if _beamsearch_patched:
        return
    with _beamsearch_patch_lock:
        if _beamsearch_patched:
            return
        orig_beam = easyocr_utils.ctcBeamSearch

        def safe_ctc_beam_search(
            mat: np.ndarray,
            classes: List[str],
            ignore_idx: List[int],
            lm: Any,
            beamWidth: int = 25,
            dict_list: Optional[List[str]] = None,
        ) -> str:
            return orig_beam(
                np.asarray(mat, dtype=np.float64),
                classes,
                ignore_idx,
                lm,
                beamWidth=beamWidth,
                dict_list=dict_list if dict_list is not None else [],
            )

        easyocr_utils.ctcBeamSearch = safe_ctc_beam_search
        _beamsearch_patched = True


class HandwritingProcessor:
    """Mengelola prapemrosesan OpenCV, deteksi fokus, dan inferensi EasyOCR."""

    MIN_WIDTH_UPSCALE = 800
    MAX_WIDTH_DOWNSCALE = 2000
    TARGET_WIDTH_SMALL = 1100
    TARGET_WIDTH_LARGE = 1150
    FOCUS_CHECK_WIDTH = 480
    MIN_BLOCK_HEIGHT = 100
    BLOCK_TARGET_HEIGHT = 108
    LINE_TARGET_HEIGHT = 80
    OCR_PADDING = 35
    TEXT_BLOCK_PADDING = 20
    CC_MIN_AREA = 12
    NOISE_FILTER_MIN_CONF = 0.35
    MOTION_EMA_ALPHA = 0.35
    VALID_SHORT_WORDS = frozenset(
        {"di", "ke", "ya", "no", "id", "en", "or", "in", "on", "to", "of", "is", "by", "at", "it", "an", "as", "do", "ai", "ok"}
    )
    MAX_DESKEW_DEG = 12.0
    SESSION_TTL_SECONDS = 60.0
    OCR_ALLOWLIST = (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789.,!?-():/' "
    )

    def __init__(self, languages: Optional[List[str]] = None) -> None:
        self.languages = languages or ["id", "en"]
        self._reader: Optional[easyocr.Reader] = None
        self._reader_lock = threading.Lock()
        self._ocr_infer_lock = threading.Lock()
        self._is_loading = False
        self._load_error: Optional[str] = None

        # session_id -> (blurred_frame, last_timestamp, ema_motion_score)
        self._session_frames: Dict[str, Tuple[np.ndarray, float, Optional[float]]] = {}
        self._session_lock = threading.Lock()

    def get_model_status(self) -> Dict[str, Any]:
        """Mengembalikan status kesiapan model EasyOCR."""
        return {
            "model_ready": self._reader is not None,
            "model_loading": self._is_loading,
            "model_error": self._load_error,
            "languages": self.languages,
        }

    def warmup_async(self) -> None:
        """Memuat model EasyOCR di background thread agar server cepat merespons."""
        if self._reader is not None or self._is_loading:
            return
        thread = threading.Thread(target=self._safe_warmup, daemon=True)
        thread.start()

    def _safe_warmup(self) -> None:
        try:
            self.get_reader()
        except Exception as exc:  # pragma: no cover - defensive logging
            self._load_error = str(exc)

    def get_reader(self) -> easyocr.Reader:
        """Mengembalikan instance singleton EasyOCR secara thread-safe."""
        if self._reader is not None:
            return self._reader

        with self._reader_lock:
            if self._reader is not None:
                return self._reader
            self._is_loading = True
            self._load_error = None
            try:
                _install_safe_beamsearch_wrapper()
                use_gpu = False
                try:
                    import torch

                    use_gpu = bool(torch.cuda.is_available())
                except Exception:
                    use_gpu = False

                self._reader = easyocr.Reader(self.languages, gpu=use_gpu)
            except Exception as exc:
                self._load_error = str(exc)
                raise
            finally:
                self._is_loading = False

        return self._reader

    @staticmethod
    def decode_image(image_bytes: bytes) -> np.ndarray:
        """Mendekode byte gambar menjadi array BGR OpenCV."""
        if not image_bytes:
            raise ValueError("File gambar kosong.")
        np_arr = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ValueError(
                "Format gambar tidak dapat dibaca. Gunakan file JPG, JPEG, atau PNG yang valid."
            )
        return image

    @staticmethod
    def encode_base64_png(image: np.ndarray) -> str:
        """Mengonversi citra OpenCV ke Data URI PNG base64."""
        ok, buffer = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("Gagal mengodekan citra tahapan ke PNG.")
        b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    @staticmethod
    def crop_normalized_roi(
        image: np.ndarray, roi: Optional[NormalizedROI]
    ) -> np.ndarray:
        """Memotong area fokus (ROI) menggunakan koordinat ternormalisasi [0..1]."""
        if roi is None:
            return image.copy()

        rx, ry, rw, rh = roi
        h, w = image.shape[:2]

        rx = max(0.0, min(0.95, float(rx)))
        ry = max(0.0, min(0.95, float(ry)))
        rw = max(0.05, min(1.0 - rx, float(rw)))
        rh = max(0.05, min(1.0 - ry, float(rh)))

        x1 = int(round(rx * w))
        y1 = int(round(ry * h))
        x2 = int(round((rx + rw) * w))
        y2 = int(round((ry + rh) * h))

        x1 = max(0, min(w - 10, x1))
        y1 = max(0, min(h - 10, y1))
        x2 = max(x1 + 10, min(w, x2))
        y2 = max(y1 + 10, min(h, y2))

        return image[y1:y2, x1:x2].copy()

    @classmethod
    def normalize_roi_dimensions(cls, image: np.ndarray) -> np.ndarray:
        """Menormalisasi lebar citra ke kisaran 1000-1200px (jika <800px atau >2000px) dengan INTER_CUBIC."""
        h, w = image.shape[:2]
        if w <= 0 or h <= 0:
            return image

        if w < cls.MIN_WIDTH_UPSCALE:
            target_w = cls.TARGET_WIDTH_SMALL
        elif w > cls.MAX_WIDTH_DOWNSCALE:
            target_w = cls.TARGET_WIDTH_LARGE
        else:
            return image

        scale = target_w / float(w)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def apply_unsharp_mask(
        image: np.ndarray, sigma: float = 1.2, amount: float = 0.35
    ) -> np.ndarray:
        """Menerapkan penajaman ringan Unsharp Masking memakai GaussianBlur + addWeighted."""
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
        return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)

    @staticmethod
    def _smart_postprocess_token(token: str) -> str:
        """Mengoreksi digit nyasar (0, 1, |, 5, 8) di tengah kata huruf tanpa mengubah angka murni."""
        return get_correction_dictionary().fix_confused_digits_in_token(token)

    @classmethod
    def clean_ocr_text(
        cls, text: str, use_dictionary: bool = True, cutoff: float = 0.78
    ) -> str:
        """Post-processing cerdas: rapikan spasi, benahi angka nyasar, dan koreksi ejaan kamus ID/EN."""
        if not text:
            return ""
        if use_dictionary:
            return get_correction_dictionary().postprocess_text(text, cutoff=cutoff)
        cleaned_lines: List[str] = []
        for raw_line in text.splitlines():
            line = re.sub(
                r"[A-Za-z0-9\|]+",
                lambda m: cls._smart_postprocess_token(m.group(0)),
                raw_line,
            )
            line = re.sub(r"[ \t]{2,}", " ", line).strip()
            if line:
                cleaned_lines.append(line)
        return "\n".join(cleaned_lines)

    @classmethod
    def _clean_ocr_token(cls, text: str, use_dictionary: bool = False) -> str:
        """Membersihkan artefak noise ringan dan kesalahan karakter OCR per segmen teks."""
        cleaned = (text or "").strip()
        if not cleaned:
            return ""
        if re.fullmatch(r"[\.\,\;\:\'\-\_\*\+\=\|]+", cleaned):
            return ""
        cleaned = re.sub(r"^['\"`]+(?=[A-Za-z0-9])", "", cleaned)
        cleaned = re.sub(r"(?<=[A-Za-z]);+$", "", cleaned)
        return cls.clean_ocr_text(cleaned, use_dictionary=use_dictionary)

    @classmethod
    def auto_deskew(
        cls,
        foreground_mask: np.ndarray,
        target_image: np.ndarray,
        border_value: Optional[Any] = None,
        max_deg: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
        """Meluruskan kemiringan tulisan otomatis memakai cv2.minAreaRect."""
        h, w = target_image.shape[:2]
        angle_limit = cls.MAX_DESKEW_DEG if max_deg is None else float(max_deg)

        def _long_edge_angle(rect: Any) -> float:
            box = cv2.boxPoints(rect)
            d0 = box[1] - box[0]
            d1 = box[2] - box[1]
            vec = d0 if float(np.hypot(*d0)) >= float(np.hypot(*d1)) else d1
            if vec[0] < 0:
                vec = -vec
            return float(np.degrees(np.arctan2(vec[1], vec[0])))

        # Kelompokkan huruf per baris secara horizontal sementara agar sudut garis lebih stabil
        horiz_mask = cv2.dilate(
            foreground_mask, np.ones((1, 17), np.uint8), iterations=1
        )
        contours, _ = cv2.findContours(
            horiz_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        line_angles: List[float] = []
        for cnt in contours:
            if cv2.contourArea(cnt) < 80:
                continue
            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            if max(rw, rh) < 2.2 * max(1.0, min(rw, rh)):
                continue
            deg = _long_edge_angle(rect)
            if abs(deg) <= 25.0:
                line_angles.append(deg)

        if line_angles:
            raw_deg = float(np.median(line_angles))
        else:
            pts = cv2.findNonZero(foreground_mask)
            if pts is None or len(pts) < 20:
                return target_image, None, 0.0
            rect = cv2.minAreaRect(pts)
            raw_deg = _long_edge_angle(rect)
            if abs(raw_deg) > 25.0:
                return target_image, None, 0.0

        corr_deg = max(-angle_limit, min(angle_limit, raw_deg))
        if abs(corr_deg) < 0.6:
            return target_image, None, 0.0

        rot_matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), corr_deg, 1.0)
        if border_value is None:
            border_val: Any = 255 if len(target_image.shape) == 2 else (255, 255, 255)
        else:
            border_val = border_value
        deskewed = cv2.warpAffine(
            target_image,
            rot_matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_val,
        )
        return deskewed, rot_matrix, round(corr_deg, 2)

    def reset_session(self, session_id: str = "default") -> None:
        """Menghapus riwayat frame & EMA sensor gerak agar penguncian dapat diulang bersih."""
        with self._session_lock:
            self._session_frames.pop(session_id, None)

    def check_frame_focus_and_stability(
        self,
        image_bytes: bytes,
        session_id: str = "default",
        sharpness_threshold: float = 80.0,
        motion_threshold: float = 4.0,
        roi: Optional[NormalizedROI] = None,
    ) -> Dict[str, Any]:
        """Menghitung ketajaman (Laplacian Variance) dan kestabilan gerak dengan peredam EMA."""
        frame_bgr = self.decode_image(image_bytes)
        roi_bgr = self.crop_normalized_roi(frame_bgr, roi)
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        h, w = gray.shape[:2]
        if w != self.FOCUS_CHECK_WIDTH:
            scale = self.FOCUS_CHECK_WIDTH / float(w)
            target_h = max(32, int(round(h * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            gray = cv2.resize(gray, (self.FOCUS_CHECK_WIDTH, target_h), interpolation=interp)

        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        sharpness_score = float(laplacian.var())

        curr_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        now = time.monotonic()

        with self._session_lock:
            self._prune_stale_sessions(now)
            prev_entry = self._session_frames.get(session_id)
            if prev_entry is not None and prev_entry[0].shape == curr_blur.shape:
                prev_blur, _, prev_ema = prev_entry
                diff = cv2.absdiff(prev_blur, curr_blur)
                raw_motion = float(np.mean(diff))
                if prev_ema is None:
                    ema_motion = raw_motion
                else:
                    ema_motion = (
                        self.MOTION_EMA_ALPHA * raw_motion
                        + (1.0 - self.MOTION_EMA_ALPHA) * prev_ema
                    )
                has_prev = True
            else:
                raw_motion = 999.0
                ema_motion = 999.0
                has_prev = False
            self._session_frames[session_id] = (
                curr_blur,
                now,
                ema_motion if has_prev else None,
            )

        motion_score = ema_motion
        is_sharp = sharpness_score >= sharpness_threshold
        is_still = has_prev and (motion_score <= motion_threshold)
        is_stable = is_sharp and is_still

        if not is_sharp:
            status_text = "Blur / Kurang Fokus"
        elif not is_still:
            status_text = "Bergerak — Tahan Diam"
        else:
            status_text = "Fokus & Stabil"

        return {
            "sharpness_score": round(sharpness_score, 2),
            "motion_score": round(motion_score if has_prev else 0.0, 2),
            "raw_motion_score": round(raw_motion if has_prev else 0.0, 2),
            "has_previous_frame": has_prev,
            "is_sharp": is_sharp,
            "is_still": is_still,
            "is_stable": is_stable,
            "status_text": status_text,
            "sharpness_threshold": sharpness_threshold,
            "motion_threshold": motion_threshold,
        }

    def _prune_stale_sessions(self, now: float) -> None:
        stale_keys = [
            key
            for key, entry in self._session_frames.items()
            if (now - entry[1]) > self.SESSION_TTL_SECONDS
        ]
        for key in stale_keys:
            self._session_frames.pop(key, None)

    @staticmethod
    def _estimate_detections_tilt_rad(detections: List[TextDetection]) -> float:
        """Mengestimasi sudut kemiringan dominan dari kotak deteksi."""
        angles: List[float] = []
        for det in detections:
            if len(det.bbox) >= 2:
                dx = float(det.bbox[1][0] - det.bbox[0][0])
                dy = float(det.bbox[1][1] - det.bbox[0][1])
                if abs(dx) >= 8.0:
                    angles.append(float(np.arctan2(dy, dx)))

        tilted_angles = [a for a in angles if abs(a) > 0.015]
        if len(tilted_angles) >= 2:
            tilt_rad = float(np.median(tilted_angles))
        else:
            tilt_rad = float(np.median(angles)) if angles else 0.0

        return 0.0 if abs(tilt_rad) > np.deg2rad(35.0) else tilt_rad

    @classmethod
    def _group_detections_by_line(
        cls,
        detections: List[TextDetection],
        allow_tilt_est: bool = True,
    ) -> List[List[TextDetection]]:
        """Mengelompokkan deteksi menjadi baris tulisan dari atas ke bawah lalu kiri ke kanan."""
        if not detections:
            return []

        tilt_rad = (
            cls._estimate_detections_tilt_rad(detections) if allow_tilt_est else 0.0
        )
        cos_t = float(np.cos(tilt_rad))
        sin_t = float(np.sin(tilt_rad))

        def deskew_coords(det: TextDetection) -> Tuple[float, float]:
            cx = (det.min_x + det.max_x) / 2.0
            cy = det.center_y
            return cx * cos_t + cy * sin_t, -cx * sin_t + cy * cos_t

        sorted_dets = sorted(
            detections, key=lambda d: (deskew_coords(d)[1], deskew_coords(d)[0])
        )
        lines: List[List[TextDetection]] = []
        for det in sorted_dets:
            if not lines:
                lines.append([det])
                continue
            current_line = lines[-1]
            avg_cy = sum(deskew_coords(d)[1] for d in current_line) / len(current_line)
            avg_h = sum(d.height for d in current_line) / len(current_line)
            tolerance = max(12.0, 0.55 * avg_h)
            if abs(deskew_coords(det)[1] - avg_cy) <= tolerance:
                current_line.append(det)
            else:
                lines.append([det])

        for idx, line in enumerate(lines):
            line.sort(key=lambda d: deskew_coords(d)[0])
            for det in line:
                det.line_index = idx
        return lines

    @classmethod
    def _sort_detections_reading_order(
        cls,
        raw_results: List[Any],
        roi_w: int,
        roi_h: int,
        pad: int,
        inv_rot_matrix: Optional[np.ndarray] = None,
    ) -> List[TextDetection]:
        """Mengelompokkan baris dalam koordinat lurus OCR lalu memetakan kotak kembali ke ROI asli."""
        parsed: List[TextDetection] = []
        unpadded_by_id: Dict[int, List[Tuple[float, float]]] = {}

        for item in raw_results:
            if len(item) < 3:
                continue
            raw_bbox, raw_text, raw_conf = item[0], str(item[1]).strip(), float(item[2])
            raw_text = cls._clean_ocr_token(raw_text)
            if not raw_text:
                continue

            # Simpan koordinat pada ruang OCR (sudah dikurangi padding, belum di-unwarp) agar urutan baris 100% akurat
            unpadded_pts: List[Tuple[float, float]] = [
                (float(pt[0]) - pad, float(pt[1]) - pad) for pt in raw_bbox
            ]
            int_ocr_pts: List[List[int]] = [
                [int(round(px)), int(round(py))] for px, py in unpadded_pts
            ]
            xs_u = [p[0] for p in unpadded_pts]
            ys_u = [p[1] for p in unpadded_pts]
            min_xu, max_xu = min(xs_u), max(xs_u)
            min_yu, max_yu = min(ys_u), max(ys_u)

            # Tinggi ortogonal sisi vertikal kotak (tidak menggelembung jika kotak agak miring)
            if len(unpadded_pts) >= 4:
                left_edge_h = float(
                    np.hypot(
                        unpadded_pts[3][0] - unpadded_pts[0][0],
                        unpadded_pts[3][1] - unpadded_pts[0][1],
                    )
                )
                box_h = max(1.0, left_edge_h)
            else:
                box_h = max(1.0, float(max_yu - min_yu))

            det_obj = TextDetection(
                bbox=int_ocr_pts,
                text=raw_text,
                confidence=raw_conf,
                min_x=int(round(min_xu)),
                min_y=int(round(min_yu)),
                max_x=int(round(max_xu)),
                max_y=int(round(max_yu)),
                center_y=(min_yu + max_yu) / 2.0,
                height=box_h,
                line_index=0,
            )
            unpadded_by_id[id(det_obj)] = unpadded_pts
            parsed.append(det_obj)

        # Kelompokkan baris memakai koordinat yang sudah diluruskan (allow_tilt_est=False jika Jalur B deskew aktif)
        lines = cls._group_detections_by_line(
            parsed, allow_tilt_est=(inv_rot_matrix is None)
        )
        ordered = [det for line in lines for det in line]

        # Petakan bounding box kembali ke koordinat ROI Tahap 1 untuk visualisasi Tahap 5
        for det in ordered:
            mapped_pts: List[List[int]] = []
            for px, py in unpadded_by_id[id(det)]:
                if inv_rot_matrix is not None:
                    ox = (
                        inv_rot_matrix[0, 0] * px
                        + inv_rot_matrix[0, 1] * py
                        + inv_rot_matrix[0, 2]
                    )
                    oy = (
                        inv_rot_matrix[1, 0] * px
                        + inv_rot_matrix[1, 1] * py
                        + inv_rot_matrix[1, 2]
                    )
                    px, py = ox, oy
                ix = max(0, min(roi_w - 1, int(round(px))))
                iy = max(0, min(roi_h - 1, int(round(py))))
                mapped_pts.append([ix, iy])

            xs = [p[0] for p in mapped_pts]
            ys = [p[1] for p in mapped_pts]
            det.bbox = mapped_pts
            det.min_x = min(xs)
            det.min_y = min(ys)
            det.max_x = max(xs)
            det.max_y = max(ys)
            det.center_y = (det.min_y + det.max_y) / 2.0

        return ordered

    @classmethod
    def _group_text_lines(cls, ordered_detections: List[TextDetection]) -> str:
        """Menggabungkan segmen terurut menjadi paragraf teks digital sesuai indeks baris."""
        if not ordered_detections:
            return ""
        grouped: Dict[int, List[TextDetection]] = {}
        for det in ordered_detections:
            grouped.setdefault(det.line_index, []).append(det)
        raw_paragraph = "\n".join(
            " ".join(d.text for d in grouped[idx] if d.text)
            for idx in sorted(grouped.keys())
        )
        return cls.clean_ocr_text(raw_paragraph)

    @staticmethod
    def _draw_detection_visualization(
        roi_bgr: np.ndarray, detections: List[TextDetection]
    ) -> np.ndarray:
        """Menggambar bounding box hijau dan label indeks + confidence di sekitar teks."""
        vis = roi_bgr.copy()
        h, w = vis.shape[:2]
        box_color = (40, 225, 65)  # Hijau terang (BGR)
        text_color = (10, 20, 15)

        for idx, det in enumerate(detections, start=1):
            pts = np.array(det.bbox, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=True, color=box_color, thickness=2)

            label = f"#{idx} {det.confidence * 100:.0f}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.48
            thickness = 1
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

            lx = max(0, min(w - tw - 8, det.min_x))
            ly = det.min_y - 6
            if ly - th - 4 < 0:
                ly = min(h - 4, det.max_y + th + 6)

            cv2.rectangle(
                vis,
                (lx, max(0, ly - th - 4)),
                (min(w - 1, lx + tw + 6), min(h - 1, ly + baseline)),
                box_color,
                cv2.FILLED,
            )
            cv2.putText(
                vis,
                label,
                (lx + 3, max(th + 2, ly - 1)),
                font,
                font_scale,
                text_color,
                thickness,
                cv2.LINE_AA,
            )

        return vis

    @staticmethod
    def _ensure_dark_ink_polarity(gray: np.ndarray) -> np.ndarray:
        """Membalik polaritas jika citra berisi teks terang di atas latar gelap."""
        sm_probe = cv2.medianBlur(gray, 3)
        bg_probe = cv2.GaussianBlur(sm_probe, (51, 51), 0)
        pos_spikes = int(
            np.sum((sm_probe.astype(np.int16) - bg_probe.astype(np.int16)) > 30)
        )
        neg_spikes = int(
            np.sum((bg_probe.astype(np.int16) - sm_probe.astype(np.int16)) > 30)
        )
        if float(np.median(sm_probe)) < 135.0 and pos_spikes > neg_spikes * 1.05:
            return cv2.bitwise_not(gray)
        return gray

    @staticmethod
    def _remove_background_shadow(gray: np.ndarray) -> np.ndarray:
        """Menghapus bayangan latar memakai pembagian terhadap GaussianBlur (51, 51)."""
        bg_blur = cv2.GaussianBlur(gray, (51, 51), 0)
        return cv2.divide(gray, np.maximum(bg_blur, 1), scale=255)

    @staticmethod
    def _remove_horizontal_notebook_lines(thresh_inv: np.ndarray) -> np.ndarray:
        """Menghapus garis buku tulis horizontal memakai kernel (50, 1) tanpa memutus batang huruf."""
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
        h_lines = cv2.morphologyEx(thresh_inv, cv2.MORPH_OPEN, horiz_kernel)
        # Lindungi batang huruf vertikal (tinggi >= 4px) agar garis buku tidak melubangi huruf b,d,t,l,p
        vertical_stems = cv2.erode(
            thresh_inv, np.ones((4, 1), np.uint8), iterations=1
        )
        pure_lines = cv2.subtract(h_lines, vertical_stems)
        return cv2.subtract(thresh_inv, pure_lines)

    @classmethod
    def _clean_small_noise_cc(cls, fg_mask: np.ndarray) -> np.ndarray:
        """Connected-Component Filtering: hapus noise <12 piksel, pertahankan titik i/j & tanda baca."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            fg_mask, connectivity=8
        )
        if num_labels <= 1:
            return fg_mask

        areas = stats[1:, cv2.CC_STAT_AREA]
        keep_ids = np.zeros(num_labels, dtype=np.uint8)

        # Komponen huruf utama (>= 12 px) selalu dipertahankan
        large_ids = np.where(areas >= cls.CC_MIN_AREA)[0] + 1
        keep_ids[large_ids] = 255
        core_mask = keep_ids[labels]

        # Zona sekitar huruf utama untuk menjaga titik huruf i/j serta tanda baca (.,:;!?)
        neighbor_zone = cv2.dilate(
            core_mask, np.ones((27, 9), np.uint8), iterations=1
        )

        # Evaluasi komponen kecil 3..11 px: simpan hanya jika tepat di zona huruf/tanda baca
        small_candidates = np.where((areas >= 3) & (areas < cls.CC_MIN_AREA))[0] + 1
        for lid in small_candidates:
            bw = int(stats[lid, cv2.CC_STAT_WIDTH])
            bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
            if max(bw, bh) > 9:
                continue
            bx = int(stats[lid, cv2.CC_STAT_LEFT])
            by = int(stats[lid, cv2.CC_STAT_TOP])
            roi_zone = neighbor_zone[by : by + bh, bx : bx + bw]
            roi_lbl = labels[by : by + bh, bx : bx + bw] == lid
            if np.any(roi_zone[roi_lbl] > 0):
                keep_ids[lid] = 255

        cleaned = keep_ids[labels]
        # MORPH_CLOSE ringan (2, 2) untuk menyambungkan goresan pulpen cepat yang sempat terputus
        return cv2.morphologyEx(
            cleaned, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8), iterations=1
        )

    @classmethod
    def _segment_line_bounds(
        cls, binary_img: np.ndarray
    ) -> List[Tuple[int, int, int, int]]:
        """Menghitung proyeksi horizontal (sumbu Y) untuk mendeteksi batas (y1, y2, x1, x2) tiap baris."""
        if binary_img is None or binary_img.size == 0:
            return []

        h, w = binary_img.shape[:2]
        is_white_bg = float(np.mean(binary_img)) > 127.0
        fg = (binary_img < 128) if is_white_bg else (binary_img > 127)

        if not np.any(fg):
            return [(0, h, 0, w)]

        if h < 105:
            return [(0, h, 0, w)]

        proj_y = np.sum(fg, axis=1)
        row_thresh = max(2, int(round(w * 0.0025)))
        active = proj_y > row_thresh
        if not np.any(active):
            return [(0, h, 0, w)]

        # Temukan rentang baris aktif berturut-turut
        raw_spans: List[List[int]] = []
        in_span = False
        start_y = 0
        for y in range(h):
            if active[y] and not in_span:
                start_y = y
                in_span = True
            elif not active[y] and in_span:
                raw_spans.append([start_y, y])
                in_span = False
        if in_span:
            raw_spans.append([start_y, h])

        # Gabungkan celah internal sempit (mis. celah titik 'i'/'j' di atas huruf)
        gap_merge_px = max(5, int(round(h * 0.015)))
        merged_spans: List[List[int]] = []
        for sp in raw_spans:
            if not merged_spans:
                merged_spans.append(sp)
            elif sp[0] - merged_spans[-1][1] <= gap_merge_px:
                merged_spans[-1][1] = sp[1]
            else:
                merged_spans.append(sp)

        # Saring fragmen tipis atau gabungkan fragmen sangat pendek ke tetangga terdekat
        filtered_spans: List[List[int]] = []
        for sp in merged_spans:
            sh = sp[1] - sp[0]
            ink_pixels = int(np.sum(proj_y[sp[0] : sp[1]]))
            if sh >= 12 and ink_pixels >= 25:
                filtered_spans.append(sp)
            elif filtered_spans and sp[0] - filtered_spans[-1][1] <= 14:
                filtered_spans[-1][1] = sp[1]

        if len(filtered_spans) <= 1:
            return [(0, h, 0, w)]

        # Beri margin vertikal aman (tanpa saling menabrak antarkotak baris) & trim tepi X longgar
        bounds: List[Tuple[int, int, int, int]] = []
        n_spans = len(filtered_spans)
        for i, (sy1, sy2) in enumerate(filtered_spans):
            prev_end = filtered_spans[i - 1][1] if i > 0 else 0
            next_start = filtered_spans[i + 1][0] if i + 1 < n_spans else h
            pad_top = min(10, max(0, (sy1 - prev_end) // 2)) if i > 0 else min(10, sy1)
            pad_bot = min(10, max(0, (next_start - sy2) // 2)) if i + 1 < n_spans else min(10, h - sy2)
            y1 = max(0, sy1 - pad_top)
            y2 = min(h, sy2 + pad_bot)

            band_fg = fg[y1:y2, :]
            xs = np.where(np.sum(band_fg, axis=0) > 0)[0]
            if len(xs) > 0:
                x1 = max(0, int(xs[0]) - 12)
                x2 = min(w, int(xs[-1]) + 13)
            else:
                x1, x2 = 0, w
            bounds.append((y1, y2, x1, x2))

        return bounds

    @classmethod
    def segmentasi_baris(cls, binary_img: np.ndarray) -> List[np.ndarray]:
        """Memotong citra biner menjadi daftar potongan baris individual via Horizontal Projection Profile."""
        bounds = cls._segment_line_bounds(binary_img)
        return [binary_img[y1:y2, x1:x2].copy() for (y1, y2, x1, x2) in bounds]

    @classmethod
    def _extract_l_clahe(cls, image_bgr: np.ndarray) -> np.ndarray:
        """Mengambil kanal L dari ruang warna LAB lalu menerapkan CLAHE(2.5, 8x8)."""
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_chan = lab[:, :, 0]
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        return clahe.apply(l_chan)

    @classmethod
    def _locate_text_region_boxes(
        cls, image_bgr: np.ndarray
    ) -> List[Tuple[int, int, int, int]]:
        """Sensor Pelacak Area Teks Otomatis (LAB L + CLAHE + Gradient + Otsu + MORPH_CLOSE 25x5)."""
        if image_bgr is None or image_bgr.size == 0:
            return []

        h, w = image_bgr.shape[:2]
        img_area = float(h * w)

        l_clahe = cls._extract_l_clahe(image_bgr)
        grad = cv2.morphologyEx(
            l_clahe, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)
        )
        otsu_thr, otsu_bin = cv2.threshold(
            grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        if otsu_thr < 18.0 or not np.any(otsu_bin):
            return [(0, 0, w, h)]

        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
        closed = cv2.morphologyEx(otsu_bin, cv2.MORPH_CLOSE, close_kernel)
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        min_area = max(240, int(img_area * 0.0007))
        raw_boxes: List[Tuple[int, int, int, int]] = []

        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            box_area = bw * bh
            if box_area < min_area or bw < 16 or bh < 10:
                continue

            aspect = bw / float(max(bh, 1))
            # Buang garis buku horizontal tipis-panjang, garis margin vertikal, dan blok vertikal non-teks
            if aspect > 28.0 and bh <= 14:
                continue
            if (aspect < 0.16 and bw <= 32) or (bh > 120 and aspect < 0.48):
                continue

            # Buang bentuk logo bulat simetris / siluet jari tepi dengan kepadatan tepi rendah
            cnt_area = float(cv2.contourArea(cnt))
            perim = float(cv2.arcLength(cnt, True))
            circularity = (4.0 * np.pi * cnt_area / (perim * perim)) if perim > 1e-3 else 0.0
            edge_density = float(np.mean(otsu_bin[by : by + bh, bx : bx + bw] > 0))
            if 0.70 <= aspect <= 1.42 and bw >= 24 and circularity > 0.62:
                continue

            # Blok teks asli kaya akan goresan berulang (bukan tepi siluet jari/meja kosong)
            if edge_density < 0.11:
                continue

            raw_boxes.append((bx, by, bx + bw, by + bh))

        if not raw_boxes:
            return [(0, 0, w, h)]

        # Gabungkan kotak segaris yang dekat secara horizontal atau bertumpuk sebelum ditambah margin 20 px
        raw_boxes.sort(key=lambda b: (b[1], b[0]))
        merged: List[List[int]] = []
        for x1, y1, x2, y2 in raw_boxes:
            placed = False
            for m in merged:
                mx1, my1, mx2, my2 = m
                y_overlap = max(0, min(y2, my2) - max(y1, my1))
                min_h = max(1, min(y2 - y1, my2 - my1))
                same_row = (y_overlap / float(min_h)) >= 0.45
                horiz_close = max(0, max(x1, mx1) - min(x2, mx2)) <= 45
                boxes_touch = (x1 <= mx2 + 10 and x2 >= mx1 - 10) and (
                    y1 <= my2 + 8 and y2 >= my1 - 8
                )
                if (same_row and horiz_close) or boxes_touch:
                    m[0] = min(mx1, x1)
                    m[1] = min(my1, y1)
                    m[2] = max(mx2, x2)
                    m[3] = max(my2, y2)
                    placed = True
                    break
            if not placed:
                merged.append([x1, y1, x2, y2])

        # Potong masing-masing blok teks dengan margin padding 20 piksel (cegah tumpang tindih antarkotak)
        pad = cls.TEXT_BLOCK_PADDING
        padded_boxes: List[Tuple[int, int, int, int]] = []
        for idx_m, (x1, y1, x2, y2) in enumerate(merged):
            above_gap = y1
            below_gap = h - y2
            for j, (ox1, oy1, ox2, oy2) in enumerate(merged):
                if j == idx_m or x2 <= ox1 or x1 >= ox2:
                    continue
                if oy2 <= y1:
                    above_gap = min(above_gap, y1 - oy2)
                if oy1 >= y2:
                    below_gap = min(below_gap, oy1 - y2)

            py1 = max(0, y1 - min(pad, max(6, above_gap // 2 if above_gap < pad * 2 else pad)))
            py2 = min(h, y2 + min(pad, max(6, below_gap // 2 if below_gap < pad * 2 else pad)))
            px1 = max(0, x1 - pad)
            px2 = min(w, x2 + pad)
            padded_boxes.append((px1, py1, px2, py2))

        padded_boxes.sort(key=lambda b: (b[1], b[0]))
        return padded_boxes

    @classmethod
    def deteksi_kandidat_teks(
        cls, image_bgr: np.ndarray
    ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """Mendeteksi blok-blok teks valid via LAB-CLAHE + MORPH_GRADIENT + Otsu + MORPH_CLOSE(25,5)."""
        boxes = cls._locate_text_region_boxes(image_bgr)
        return [
            (image_bgr[y1:y2, x1:x2].copy(), (x1, y1, x2, y2))
            for (x1, y1, x2, y2) in boxes
        ]

    @classmethod
    def _is_garbage_short_token(cls, text: str, confidence: float) -> bool:
        """Penyaringan Token Sampah: buang potongan 1-2 karakter dengan confidence < 0.35 (kecuali kata umum valid)."""
        if confidence >= cls.NOISE_FILTER_MIN_CONF:
            return False
        stripped = (text or "").strip()
        if not stripped:
            return True
        parts = [p for p in re.split(r"\s+", stripped) if p]
        if all(len(re.sub(r"[^A-Za-z0-9]", "", p)) <= 2 for p in parts):
            lower_tokens = [p.lower() for p in parts]
            if not any(tok in cls.VALID_SHORT_WORDS for tok in lower_tokens):
                return True
        return False

    @classmethod
    def _prepare_backup_soft_gray(cls, shadow_removed_or_bgr: np.ndarray) -> np.ndarray:
        """Citra L-Channel CLAHE lembut untuk membaca tulisan rapi maupun tinta sangat tipis."""
        if len(shadow_removed_or_bgr.shape) == 3:
            l_clahe = cls._extract_l_clahe(shadow_removed_or_bgr)
            return cv2.bilateralFilter(l_clahe, 7, 50, 50)
        bilateral = cv2.bilateralFilter(shadow_removed_or_bgr, 9, 75, 75)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        return clahe.apply(bilateral)

    @staticmethod
    def _invert_affine_point(
        inv_mat: Optional[np.ndarray], x: float, y: float
    ) -> Tuple[float, float]:
        if inv_mat is None:
            return x, y
        ox = inv_mat[0, 0] * x + inv_mat[0, 1] * y + inv_mat[0, 2]
        oy = inv_mat[1, 0] * x + inv_mat[1, 1] * y + inv_mat[1, 2]
        return float(ox), float(oy)

    def _run_reader_line_paragraph(self, ocr_target: np.ndarray) -> List[Any]:
        """Menjalankan EasyOCR dengan paragraph=True dan mengembalikan 3-tuple [bbox, text, conf]."""
        reader = self.get_reader()
        captured_detailed: List[Any] = []
        with self._ocr_infer_lock:
            orig_get_para = easyocr_mod.get_paragraph

            def _capturing_get_paragraph(
                raw_result: List[Any], *args: Any, **kwargs: Any
            ) -> List[Any]:
                captured_detailed.extend(raw_result)
                return orig_get_para(raw_result, *args, **kwargs)

            easyocr_mod.get_paragraph = _capturing_get_paragraph
            try:
                para_res = reader.readtext(
                    ocr_target,
                    detail=1,
                    decoder="beamsearch",
                    beamWidth=5,
                    paragraph=True,
                    add_margin=0.15,
                    text_threshold=0.45,
                    low_text=0.25,
                    allowlist=self.OCR_ALLOWLIST,
                )
            finally:
                easyocr_mod.get_paragraph = orig_get_para

        if not para_res:
            return []

        # Peta balik confidence asli dari segmen mentah sebelum digabung get_paragraph()
        enriched: List[Any] = []
        raw_boxes = []
        for item in captured_detailed:
            if len(item) >= 3:
                xs = [float(p[0]) for p in item[0]]
                ys = [float(p[1]) for p in item[0]]
                raw_boxes.append((min(xs), min(ys), max(xs), max(ys), float(item[2])))

        for item in para_res:
            if len(item) < 2:
                continue
            pbox, ptext = item[0], item[1]
            if len(item) >= 3:
                enriched.append([pbox, ptext, float(item[2])])
                continue

            pxs = [float(p[0]) for p in pbox]
            pys = [float(p[1]) for p in pbox]
            px1, py1, px2, py2 = min(pxs), min(pys), max(pxs), max(pys)
            matched_confs = [
                conf
                for (rx1, ry1, rx2, ry2, conf) in raw_boxes
                if rx1 <= px2 + 8 and rx2 >= px1 - 8 and ry1 <= py2 + 8 and ry2 >= py1 - 8
            ]
            if not matched_confs and raw_boxes:
                matched_confs = [c for (_, _, _, _, c) in raw_boxes]
            avg_c = float(sum(matched_confs) / len(matched_confs)) if matched_confs else 0.0
            enriched.append([pbox, ptext, avg_c])

        return enriched

    def _run_reader(self, ocr_target: np.ndarray) -> List[Any]:
        """Menjalankan EasyOCR dengan parameter optimal tanpa penggabungan paragraf penuh."""
        reader = self.get_reader()
        with self._ocr_infer_lock:
            return reader.readtext(
                ocr_target,
                detail=1,
                paragraph=False,
                decoder="beamsearch",
                beamWidth=5,
                mag_ratio=1.5,
                add_margin=0.15,
                text_threshold=0.45,
                low_text=0.25,
                width_ths=0.7,
                ycenter_ths=0.5,
                allowlist=self.OCR_ALLOWLIST,
            )

    @staticmethod
    def _score_candidate(detections: List[TextDetection]) -> float:
        """Menghitung skor gabungan terbaik dari rata-rata confidence dikali jumlah karakter valid."""
        if not detections:
            return 0.0
        avg_conf = sum(d.confidence for d in detections) / len(detections)
        valid_chars = sum(1 for d in detections for ch in d.text if ch.isalnum())
        if valid_chars <= 0:
            return 0.0
        return avg_conf * float(valid_chars)

    def _decode_line_strip(
        self,
        raw_results: List[Any],
        roi_w: int,
        roi_h: int,
        line_index: int,
        scale: float,
        inv_local_rot: Optional[np.ndarray],
        offset_xy: Tuple[int, int],
        inv_global_rot: Optional[np.ndarray],
    ) -> List[TextDetection]:
        """Memetakan deteksi per blok/baris kembali ke koordinat blok lalu menyaring token sampah."""
        ox_off, oy_off = offset_xy
        dets: List[TextDetection] = []
        for item in raw_results:
            if len(item) < 3:
                continue
            raw_bbox, raw_text, raw_conf = item[0], str(item[1]).strip(), float(item[2])
            if self._is_garbage_short_token(raw_text, raw_conf):
                continue
            cleaned_text = self._clean_ocr_token(raw_text, use_dictionary=True)
            if not cleaned_text or self._is_garbage_short_token(cleaned_text, raw_conf):
                continue

            pts: List[List[int]] = []
            for pt in raw_bbox:
                lx = (float(pt[0]) - self.OCR_PADDING) / scale
                ly = (float(pt[1]) - self.OCR_PADDING) / scale
                lx, ly = self._invert_affine_point(inv_local_rot, lx, ly)
                gx, gy = self._invert_affine_point(
                    inv_global_rot, lx + ox_off, ly + oy_off
                )
                ix = max(0, min(roi_w - 1, int(round(gx))))
                iy = max(0, min(roi_h - 1, int(round(gy))))
                pts.append([ix, iy])

            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            dets.append(
                TextDetection(
                    bbox=pts,
                    text=cleaned_text,
                    confidence=raw_conf,
                    min_x=min_x,
                    min_y=min_y,
                    max_x=max_x,
                    max_y=max_y,
                    center_y=(min_y + max_y) / 2.0,
                    height=max(1.0, float(max_y - min_y)),
                    line_index=line_index,
                )
            )
        dets.sort(key=lambda d: d.min_x)
        return dets

    @staticmethod
    def _deduplicate_detections(
        detections: List[TextDetection],
    ) -> List[TextDetection]:
        """Mencegah deteksi duplikat apabila dua kotak kandidat bertumpuk di baris yang sama."""
        if len(detections) <= 1:
            return detections
        kept: List[TextDetection] = []
        for cand in sorted(detections, key=lambda d: (-d.confidence, d.min_y, d.min_x)):
            is_dup = False
            c_w = max(1, cand.max_x - cand.min_x)
            for prev in kept:
                p_w = max(1, prev.max_x - prev.min_x)
                x_overlap = max(0, min(cand.max_x, prev.max_x) - max(cand.min_x, prev.min_x))
                x_ratio = x_overlap / float(min(c_w, p_w))
                if x_ratio <= 0.60:
                    continue
                # Cek jarak center_y memakai tinggi huruf ortogonal agar baris sejajar yang miring tidak terhapus
                min_true_h = max(12.0, min(cand.height, prev.height))
                if abs(cand.center_y - prev.center_y) <= 0.55 * min_true_h:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(cand)
        return kept

    def _clean_block_binary(
        self, block_bgr: np.ndarray
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Optional[np.ndarray],
        float,
    ]:
        """Membersihkan blok teks: Shadow Divide 51x51 + Bilateral + Adaptive (35,15) + Line (50,1) + CC (<12px)."""
        block_gray = cv2.cvtColor(block_bgr, cv2.COLOR_BGR2GRAY)
        work_gray = self._ensure_dark_ink_polarity(block_gray)
        inverted_polarity = not np.array_equal(work_gray, block_gray)

        raw_shadow = self._remove_background_shadow(work_gray)
        probe_thresh = cv2.adaptiveThreshold(
            raw_shadow,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            35,
            15,
        )
        probe_clean = self._remove_horizontal_notebook_lines(probe_thresh)
        shadow_removed, rot_mat, deskew_deg = self.auto_deskew(
            probe_clean, raw_shadow, border_value=255, max_deg=self.MAX_DESKEW_DEG
        )

        # Haluskan tekstur kertas tanpa memutus goresan tinta
        bilateral_clean = cv2.bilateralFilter(shadow_removed, 7, 50, 50)
        thresh_inv = cv2.adaptiveThreshold(
            bilateral_clean,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            35,
            15,
        )
        thresh_no_lines = self._remove_horizontal_notebook_lines(thresh_inv)
        closed_fg = self._clean_small_noise_cc(thresh_no_lines)
        clean_binary = cv2.bitwise_not(closed_fg)

        # Versi L-Channel CLAHE lembut sejajar dengan deskew untuk pembacaan multi-kandidat
        l_clahe_full = self._prepare_backup_soft_gray(block_bgr)
        if inverted_polarity:
            l_clahe_full = cv2.bitwise_not(l_clahe_full)
        if rot_mat is not None:
            bh, bw = l_clahe_full.shape[:2]
            bg_med = int(round(float(np.median(l_clahe_full))))
            l_clahe_aligned = cv2.warpAffine(
                l_clahe_full,
                rot_mat,
                (bw, bh),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=bg_med,
            )
        else:
            l_clahe_aligned = l_clahe_full

        return (
            shadow_removed,
            thresh_no_lines,
            closed_fg,
            clean_binary,
            l_clahe_aligned,
            rot_mat,
            deskew_deg,
        )

    def process_image(
        self,
        image_bytes: bytes,
        use_preprocessing: bool = True,
        roi: Optional[NormalizedROI] = None,
        encode_stages: bool = True,
        return_cv_stages: bool = False,
    ) -> Dict[str, Any]:
        """Menjalankan pelacak blok teks (LAB-CLAHE), pembersihan biner/L-CLAHE, OCR multi-kandidat, dan koreksi kamus."""
        start_time = time.perf_counter()

        raw_bgr = self.decode_image(image_bytes)
        roi_cropped = self.crop_normalized_roi(raw_bgr, roi)
        roi_bgr = self.normalize_roi_dimensions(roi_cropped)
        roi_h, roi_w = roi_bgr.shape[:2]

        # Hitung ketajaman citra ROI (Laplacian Variance)
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        sharpness_score = round(float(cv2.Laplacian(roi_gray, cv2.CV_64F).var()), 2)

        # Tahap 1: Citra Asli (ROI Crop)
        stage1_b64 = self.encode_base64_png(roi_bgr) if encode_stages else None
        page_shadow_vis: Optional[np.ndarray] = None
        page_thresh_vis: Optional[np.ndarray] = None
        stage4_vis_img: Optional[np.ndarray] = None

        stages: List[Dict[str, Any]] = [
            {
                "stage": 1,
                "name": "Tahap 1: Citra Asli (ROI Crop)",
                "description": f"Potongan area fokus ternormalisasi ({roi_w}×{roi_h} px).",
                "skipped": False,
                "image_base64": stage1_b64,
            }
        ]

        deskew_angle_deg = 0.0
        selected_path = "raw"
        all_detections: List[TextDetection] = []

        if use_preprocessing:
            sharpened_bgr = self.apply_unsharp_mask(roi_bgr)

            # 1. Sensor Pelacak Area Teks Otomatis (LAB L-Channel + CLAHE + Gradient + Otsu + MORPH_CLOSE 25x5)
            candidate_blocks = self.deteksi_kandidat_teks(sharpened_bgr)
            num_blocks = len(candidate_blocks)

            # Visualisasi pipeline halaman penuh untuk Galeri Tahap 2-4
            (
                page_shadow,
                page_thresh_no_lines,
                _page_closed_fg,
                page_clean_bin,
                _,
                _page_rot,
                deskew_angle_deg,
            ) = self._clean_block_binary(sharpened_bgr)

            stage4_vis = cv2.cvtColor(page_clean_bin, cv2.COLOR_GRAY2BGR)
            for bx1, by1, bx2, by2 in [b for (_, b) in candidate_blocks]:
                cv2.rectangle(stage4_vis, (bx1, by1), (bx2 - 1, by2 - 1), (220, 150, 40), 1)

            running_line_idx = 0
            winner_bin_count = 0
            winner_lclahe_count = 0

            for block_bgr, (bx1, by1, bx2, by2) in candidate_blocks:
                bh_orig, bw_orig = block_bgr.shape[:2]

                # Auto-upscale proporsional jika tinggi potongan blok < 100 piksel
                if bh_orig < self.MIN_BLOCK_HEIGHT:
                    up_scale = min(
                        3.2,
                        float(self.BLOCK_TARGET_HEIGHT) / float(max(bh_orig, 1)),
                        2200.0 / float(max(bw_orig, 1)),
                    )
                    if up_scale > 1.0:
                        block_proc = cv2.resize(
                            block_bgr,
                            (
                                max(16, int(round(bw_orig * up_scale))),
                                max(16, int(round(bh_orig * up_scale))),
                            ),
                            interpolation=cv2.INTER_CUBIC,
                        )
                    else:
                        up_scale = 1.0
                        block_proc = block_bgr
                else:
                    up_scale = 1.0
                    block_proc = block_bgr

                b_proc_h, b_proc_w = block_proc.shape[:2]
                (
                    _b_shadow,
                    _b_thresh,
                    b_closed_fg,
                    b_clean_bin,
                    b_l_clahe,
                    b_rot,
                    _b_deg,
                ) = self._clean_block_binary(block_proc)
                inv_block_rot = (
                    cv2.invertAffineTransform(b_rot) if b_rot is not None else None
                )

                sub_bounds = self._segment_line_bounds(b_closed_fg)
                for (sy1, sy2, sx1, sx2) in sub_bounds:
                    sub_bin = b_clean_bin[sy1:sy2, sx1:sx2]
                    sub_fg = b_closed_fg[sy1:sy2, sx1:sx2]
                    sub_l = b_l_clahe[sy1:sy2, sx1:sx2]

                    sub_bin_aligned, local_rot, _ = self.auto_deskew(
                        sub_fg, sub_bin, border_value=255, max_deg=10.0
                    )
                    if local_rot is not None:
                        lh_r, lw_r = sub_l.shape[:2]
                        sub_l_aligned = cv2.warpAffine(
                            sub_l,
                            local_rot,
                            (lw_r, lh_r),
                            flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=int(round(float(np.median(sub_l)))),
                        )
                        inv_local_rot = cv2.invertAffineTransform(local_rot)
                    else:
                        sub_l_aligned = sub_l
                        inv_local_rot = None

                    fg_aligned = sub_bin_aligned < 128
                    ys_ink = np.where(np.sum(fg_aligned, axis=1) > 0)[0]
                    ink_h = (
                        max(14.0, float(ys_ink[-1] - ys_ink[0] + 1))
                        if len(ys_ink) >= 2
                        else float(max(14, sub_bin_aligned.shape[0]))
                    )
                    sh_s, sw_s = sub_bin_aligned.shape[:2]
                    if len(sub_bounds) == 1 and ink_h > 150.0:
                        sub_scale = 1.0
                    else:
                        raw_s = self.LINE_TARGET_HEIGHT / ink_h
                        max_ws = 2400.0 / float(max(sw_s, 1))
                        sub_scale = max(0.65, min(3.0, raw_s, max_ws))

                    if abs(sub_scale - 1.0) > 1e-3:
                        rw_s = max(16, int(round(sw_s * sub_scale)))
                        rh_s = max(16, int(round(sh_s * sub_scale)))
                        bin_norm = cv2.resize(
                            sub_bin_aligned, (rw_s, rh_s), interpolation=cv2.INTER_CUBIC
                        )
                        l_norm = cv2.resize(
                            sub_l_aligned, (rw_s, rh_s), interpolation=cv2.INTER_CUBIC
                        )
                    else:
                        bin_norm = sub_bin_aligned
                        l_norm = sub_l_aligned

                    bin_pad = np.ascontiguousarray(
                        cv2.copyMakeBorder(
                            bin_norm,
                            self.OCR_PADDING,
                            self.OCR_PADDING,
                            self.OCR_PADDING,
                            self.OCR_PADDING,
                            cv2.BORDER_CONSTANT,
                            value=255,
                        )
                    )
                    l_pad = np.ascontiguousarray(
                        cv2.copyMakeBorder(
                            l_norm,
                            self.OCR_PADDING,
                            self.OCR_PADDING,
                            self.OCR_PADDING,
                            self.OCR_PADDING,
                            cv2.BORDER_CONSTANT,
                            value=255,
                        )
                    )

                    # Jalankan EasyOCR pada biner bersih DAN versi L-Channel CLAHE lembut
                    raw_bin = self._run_reader_line_paragraph(bin_pad)
                    raw_l = self._run_reader_line_paragraph(l_pad)

                    dets_bin = self._decode_line_strip(
                        raw_bin,
                        roi_w=b_proc_w,
                        roi_h=b_proc_h,
                        line_index=running_line_idx,
                        scale=sub_scale,
                        inv_local_rot=inv_local_rot,
                        offset_xy=(sx1, sy1),
                        inv_global_rot=inv_block_rot,
                    )
                    dets_l = self._decode_line_strip(
                        raw_l,
                        roi_w=b_proc_w,
                        roi_h=b_proc_h,
                        line_index=running_line_idx,
                        scale=sub_scale,
                        inv_local_rot=inv_local_rot,
                        offset_xy=(sx1, sy1),
                        inv_global_rot=inv_block_rot,
                    )

                    score_bin = self._score_candidate(dets_bin)
                    score_l = self._score_candidate(dets_l)
                    if score_l > score_bin:
                        chosen_sub = dets_l
                        winner_lclahe_count += 1
                    else:
                        chosen_sub = dets_bin
                        winner_bin_count += 1

                    # Petakan koordinat blok ter-upscale ke koordinat ROI penuh Tahap 1
                    for d in chosen_sub:
                        mapped = []
                        for px, py in d.bbox:
                            gx = max(0, min(roi_w - 1, int(round(bx1 + (px / up_scale)))))
                            gy = max(0, min(roi_h - 1, int(round(by1 + (py / up_scale)))))
                            mapped.append([gx, gy])
                        xs_m = [p[0] for p in mapped]
                        ys_m = [p[1] for p in mapped]
                        d.bbox = mapped
                        d.min_x, d.max_x = min(xs_m), max(xs_m)
                        d.min_y, d.max_y = min(ys_m), max(ys_m)
                        d.center_y = (d.min_y + d.max_y) / 2.0
                        if len(mapped) >= 4:
                            d.height = max(
                                1.0,
                                float(
                                    np.hypot(
                                        mapped[3][0] - mapped[0][0],
                                        mapped[3][1] - mapped[0][1],
                                    )
                                ),
                            )
                        else:
                            d.height = max(1.0, float(d.max_y - d.min_y))
                    all_detections.extend(chosen_sub)
                    running_line_idx += 1

            ordered_detections = self._deduplicate_detections(all_detections)
            lines_ordered = self._group_detections_by_line(
                ordered_detections, allow_tilt_est=True
            )
            ordered_detections = [det for line in lines_ordered for det in line]

            if winner_lclahe_count == 0:
                selected_path = "region_binary"
            elif winner_bin_count == 0:
                selected_path = "region_l_clahe"
            else:
                selected_path = "region_multi_candidate"

            page_shadow_vis = page_shadow
            page_thresh_vis = cv2.bitwise_not(page_thresh_no_lines)
            stage4_vis_img = stage4_vis
            stage2_b64 = self.encode_base64_png(page_shadow_vis) if encode_stages else None
            stage3_b64 = self.encode_base64_png(page_thresh_vis) if encode_stages else None
            stage4_b64 = self.encode_base64_png(stage4_vis_img) if encode_stages else None

            stages.extend(
                [
                    {
                        "stage": 2,
                        "name": "Tahap 2: Hapus Bayangan (Divide 51×51)",
                        "description": (
                            f"Normalisasi latar Gaussian Blur 51×51 + deskew ({deskew_angle_deg:+.1f}°)."
                            if deskew_angle_deg != 0.0
                            else "Normalisasi latar dengan pembagian Gaussian Blur 51×51."
                        ),
                        "skipped": False,
                        "image_base64": stage2_b64,
                    },
                    {
                        "stage": 3,
                        "name": "Tahap 3: Adaptive Threshold & Hapus Garis",
                        "description": "Bilateral Filter + Adaptive Gaussian (35, 15) + hapus garis buku (50×1).",
                        "skipped": False,
                        "image_base64": stage3_b64,
                    },
                    {
                        "stage": 4,
                        "name": "Tahap 4: Morfologi, CC Filter & Blok Teks",
                        "description": (
                            f"{num_blocks} blok teks LAB-CLAHE • CC Filter (<{self.CC_MIN_AREA} px) • "
                            f"Voting Biner({winner_bin_count}) vs L-CLAHE({winner_lclahe_count})."
                        ),
                        "skipped": False,
                        "image_base64": stage4_b64,
                    },
                ]
            )
        else:
            stages.extend(
                [
                    {
                        "stage": 2,
                        "name": "Tahap 2: Hapus Bayangan (Divide 51×51)",
                        "description": "Dilewati karena Preprocessing OpenCV sedang OFF.",
                        "skipped": True,
                        "image_base64": None,
                    },
                    {
                        "stage": 3,
                        "name": "Tahap 3: Adaptive Threshold & Hapus Garis",
                        "description": "Dilewati karena Preprocessing OpenCV sedang OFF.",
                        "skipped": True,
                        "image_base64": None,
                    },
                    {
                        "stage": 4,
                        "name": "Tahap 4: Morfologi, CC Filter & Blok Teks",
                        "description": "Dilewati karena Preprocessing OpenCV sedang OFF.",
                        "skipped": True,
                        "image_base64": None,
                    },
                ]
            )

            ocr_target_raw = cv2.copyMakeBorder(
                roi_bgr,
                self.OCR_PADDING,
                self.OCR_PADDING,
                self.OCR_PADDING,
                self.OCR_PADDING,
                cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )
            raw_ocr = self._run_reader(np.ascontiguousarray(ocr_target_raw))
            ordered_detections = self._sort_detections_reading_order(
                raw_ocr,
                roi_w=roi_w,
                roi_h=roi_h,
                pad=self.OCR_PADDING,
                inv_rot_matrix=None,
            )

        # Tahap 5: Visualisasi Deteksi (Bounding box hijau)
        vis_bgr = self._draw_detection_visualization(roi_bgr, ordered_detections)
        stage5_b64 = self.encode_base64_png(vis_bgr) if encode_stages else None

        stages.append(
            {
                "stage": 5,
                "name": "Tahap 5: Visualisasi Deteksi",
                "description": (
                    "Bounding box hijau hasil pembacaan EasyOCR per baris + koreksi kamus ID/EN."
                    if use_preprocessing
                    else "Bounding box hijau pada teks yang dideteksi EasyOCR langsung dari citra mentah."
                ),
                "skipped": False,
                "image_base64": stage5_b64,
            }
        )

        if use_preprocessing:
            combined_text = self._group_text_lines(ordered_detections)
        else:
            raw_grouped: Dict[int, List[TextDetection]] = {}
            for det in ordered_detections:
                raw_grouped.setdefault(det.line_index, []).append(det)
            combined_text = "\n".join(
                re.sub(r"[ \t]{2,}", " ", " ".join(d.text for d in raw_grouped[idx] if d.text)).strip()
                for idx in sorted(raw_grouped.keys())
            )

        avg_confidence = (
            round(
                sum(d.confidence for d in ordered_detections)
                / len(ordered_detections)
                * 100.0,
                2,
            )
            if ordered_detections
            else 0.0
        )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 1)

        result: Dict[str, Any] = {
            "success": True,
            "preprocessing_enabled": use_preprocessing,
            "selected_path": selected_path,
            "text": combined_text,
            "average_confidence": avg_confidence,
            "detection_count": len(ordered_detections),
            "detections": [
                {
                    "id": idx,
                    "text": det.text,
                    "confidence": round(det.confidence * 100.0, 2),
                    "bbox": det.bbox,
                }
                for idx, det in enumerate(ordered_detections, start=1)
            ],
            "sharpness_score": sharpness_score,
            "deskew_angle_deg": deskew_angle_deg,
            "processing_time_ms": elapsed_ms,
            "image_dimensions": {"width": int(roi_w), "height": int(roi_h)},
            "stages": stages,
        }
        if return_cv_stages:
            result["cv_stages"] = [
                {"stage": 1, "name": stages[0]["name"], "image": roi_bgr},
                {"stage": 2, "name": stages[1]["name"], "image": page_shadow_vis},
                {"stage": 3, "name": stages[2]["name"], "image": page_thresh_vis},
                {"stage": 4, "name": stages[3]["name"], "image": stage4_vis_img},
                {"stage": 5, "name": stages[4]["name"], "image": vis_bgr},
            ]
        return result


_processor_singleton: Optional[HandwritingProcessor] = None
_singleton_lock = threading.Lock()


def get_processor() -> HandwritingProcessor:
    """Mengembalikan instance singleton HandwritingProcessor."""
    global _processor_singleton
    if _processor_singleton is None:
        with _singleton_lock:
            if _processor_singleton is None:
                _processor_singleton = HandwritingProcessor(languages=["id", "en"])
    return _processor_singleton
