"""Aplikasi terminal + OpenCV (cv2.imshow) untuk Sistem Penerjemah Tulisan Tangan OpenCV + EasyOCR."""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from buat_sampel_awal import DATASET_DIR, generate_samples
from evaluate import (
    OUTPUT_CSV,
    collect_dataset_pairs,
    compute_text_metrics,
    evaluate_dataset,
    print_summary,
)
from generate_dataset import download_iam_line_samples, generate_mass_dataset
from processor import NormalizedROI, get_processor


BASE_DIR = Path(__file__).resolve().parent
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

ROI_PRESETS: List[Tuple[str, NormalizedROI]] = [
    ("Fokus Teks", (0.12, 0.25, 0.76, 0.50)),
    ("Tengah Lebar", (0.06, 0.28, 0.88, 0.44)),
    ("Halaman Penuh", (0.04, 0.06, 0.92, 0.88)),
]

AUTO_HOLD_DURATION_SEC = 1.0
BURST_COUNT = 3
BURST_DELAY_SEC = 0.06
MICRO_JITTER_GRACE_TICKS = 2


def _print_header(title: str) -> None:
    line = "=" * 74
    print(f"\n{line}\n{title}\n{line}")


def _dataset_stats(dataset_dir: Path = DATASET_DIR) -> Dict[str, int]:
    """Menghitung ringkasan jumlah gambar dan file kunci jawaban di dataset_uji/."""
    stats = {"total_images": 0, "total_txt": 0, "iam": 0, "sampel": 0, "publik": 0, "lainnya": 0}
    if not dataset_dir.exists():
        return stats

    with os.scandir(dataset_dir) as entries:
        for entry in entries:
            if not entry.is_file():
                continue
            lower = entry.name.lower()
            if lower.endswith(".txt"):
                stats["total_txt"] += 1
            elif any(lower.endswith(ext) for ext in (".jpg", ".jpeg", ".png")):
                stats["total_images"] += 1
                if lower.startswith("iam_"):
                    stats["iam"] += 1
                elif lower.startswith("sampel_"):
                    stats["sampel"] += 1
                elif lower.startswith("publik_"):
                    stats["publik"] += 1
                else:
                    stats["lainnya"] += 1
    return stats


def _print_ocr_result(
    result: Dict[str, Any],
    label: str = "HASIL TERJEMAHAN",
    ground_truth: Optional[str] = None,
) -> None:
    """Menampilkan hasil pengenalan OCR secara rapi di terminal."""
    print(f"\n--- {label} ---")
    print(f"Preprocessing OpenCV : {'ON' if result.get('preprocessing_enabled') else 'OFF'}")
    print(f"Jalur Pemrosesan     : {result.get('selected_path', '-')}")
    print(f"Confidence Rata-Rata : {result.get('average_confidence', 0.0):.2f}%")
    print(f"Jumlah Segmen Teks   : {result.get('detection_count', 0)}")
    print(f"Ketajaman (Laplacian): {result.get('sharpness_score', 0.0):.2f}")
    print(f"Koreksi Kemiringan   : {result.get('deskew_angle_deg', 0.0):+.2f} deg")
    print(f"Waktu Proses         : {result.get('processing_time_ms', 0.0):.1f} ms")

    text_out = str(result.get("text") or "").strip()
    print("\nTeks Digital:")
    print(text_out if text_out else "(Tidak ada teks terdeteksi)")

    if ground_truth is not None:
        sim_pct, cer_pct = compute_text_metrics(ground_truth, text_out)
        print("\nPerbandingan Ground Truth (.txt):")
        print(f"  Kunci Asli : {ground_truth}")
        print(f"  Kemiripan  : {sim_pct:.2f}% | CER: {cer_pct:.2f}%")
    print("-" * 74)


def _fit_tile(img: Optional[np.ndarray], tile_w: int, tile_h: int, title: str, placeholder: str = "Dilewati") -> np.ndarray:
    """Membuat satu ubin visualisasi OpenCV berlabel untuk grid tahapan proses."""
    canvas = np.full((tile_h, tile_w, 3), (24, 30, 42), dtype=np.uint8)
    header_h = 30
    cv2.rectangle(canvas, (0, 0), (tile_w, header_h), (38, 50, 70), -1)
    cv2.putText(
        canvas,
        title[:44],
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 244, 255),
        1,
        cv2.LINE_AA,
    )

    body_h = tile_h - header_h - 10
    body_w = tile_w - 16
    if img is None or img.size == 0:
        cv2.putText(
            canvas,
            placeholder,
            (18, header_h + body_h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (150, 163, 184),
            1,
            cv2.LINE_AA,
        )
        return canvas

    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    ih, iw = bgr.shape[:2]
    scale = min(body_w / float(max(iw, 1)), body_h / float(max(ih, 1)))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)

    x_off = 8 + (body_w - nw) // 2
    y_off = header_h + 5 + (body_h - nh) // 2
    canvas[y_off : y_off + nh, x_off : x_off + nw] = resized
    cv2.rectangle(canvas, (0, 0), (tile_w - 1, tile_h - 1), (71, 85, 105), 1)
    return canvas


def build_stages_collage(cv_stages: List[Dict[str, Any]]) -> np.ndarray:
    """Menggabungkan 5 tahapan pemrosesan OpenCV menjadi 1 jendela grid 2x3."""
    tile_w, tile_h = 430, 250
    titles = [
        "1. Citra Asli (ROI)",
        "2. Hapus Bayangan (Divide 51x51)",
        "3. Adaptive Threshold + Hapus Garis",
        "4. Morfologi + CC Filter + Blok Teks",
        "5. Visualisasi Deteksi EasyOCR",
    ]
    tiles: List[np.ndarray] = []
    for idx in range(5):
        img = cv_stages[idx].get("image") if idx < len(cv_stages) else None
        tiles.append(_fit_tile(img, tile_w, tile_h, titles[idx], "Preprocessing OFF"))

    info_tile = np.full((tile_h, tile_w, 3), (20, 26, 36), dtype=np.uint8)
    cv2.rectangle(info_tile, (0, 0), (tile_w - 1, tile_h - 1), (71, 85, 105), 1)
    notes = [
        "Kontrol Jendela Visualisasi:",
        "",
        "  [S]       Simpan teks hasil ke .txt",
        "  [Q / ESC] Tutup jendela gambar",
        "  [SPACE]   Lanjut / tutup jendela",
    ]
    for line_idx, msg in enumerate(notes):
        cv2.putText(
            info_tile,
            msg,
            (20, 52 + line_idx * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (186, 230, 253) if line_idx == 0 else (203, 213, 225),
            1,
            cv2.LINE_AA,
        )
    tiles.append(info_tile)

    top_row = np.hstack(tiles[:3])
    bot_row = np.hstack(tiles[3:6])
    return np.vstack([top_row, bot_row])


def _save_text_output(text: str, prefix: str = "hasil_terjemahan") -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = BASE_DIR / f"{prefix}_{stamp}.txt"
    out_path.write_text(text.strip() + "\n", encoding="utf-8")
    return out_path


def _wait_window_or_save(window_name: str, text_to_save: str) -> None:
    """Menunggu tombol keyboard pada jendela OpenCV atau penutupan jendela [X]."""
    while True:
        try:
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

        key = cv2.waitKey(40) & 0xFF
        if key in (27, ord("q"), ord("Q"), 13, 32):
            break
        if key in (ord("s"), ord("S")):
            saved = _save_text_output(text_to_save, "hasil_statis")
            print(f"[TERSIMPAN] Teks disimpan ke: {saved}")

    try:
        cv2.destroyWindow(window_name)
    except cv2.error:
        pass


def _open_video_capture(source: str | int) -> cv2.VideoCapture:
    """Membuka sumber kamera OpenCV (indeks webcam atau URL stream)."""
    if isinstance(source, int) and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(source)


def _draw_camera_hud(
    frame_bgr: np.ndarray,
    roi: NormalizedROI,
    roi_name: str,
    use_prep: bool,
    auto_capture: bool,
    locked: bool,
    stability_pct: int,
    status_text: str,
    sharpness_score: float,
    is_sharp: bool,
    is_still: bool,
) -> np.ndarray:
    """Menggambar kotak ROI, bar kestabilan sensor, dan kontrol shortcut di frame kamera."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    rx, ry, rw, rh = roi
    x1 = max(0, int(round(rx * w)))
    y1 = max(0, int(round(ry * h)))
    x2 = min(w - 1, int(round((rx + rw) * w)))
    y2 = min(h - 1, int(round((ry + rh) * h)))

    # Gelapkan area luar ROI agar fokus visual pengguna jelas
    dimmed = (vis * 0.45).astype(np.uint8)
    dimmed[y1:y2, x1:x2] = vis[y1:y2, x1:x2]
    vis = dimmed

    if locked:
        border_color = (80, 210, 120)
        hud_label = "TERKUNCI (Hasil Terbaca) - Tekan [R] untuk scan lagi"
    elif auto_capture and is_sharp and is_still and stability_pct >= 100:
        border_color = (60, 230, 110)
        hud_label = f"FOKUS & STABIL 100% ({sharpness_score:.0f})"
    elif auto_capture and is_sharp and is_still:
        border_color = (230, 200, 50)
        hud_label = f"TAHAN DIAM {stability_pct}% ({sharpness_score:.0f})"
    else:
        border_color = (0, 195, 255)
        hud_label = f"{status_text} ({sharpness_score:.0f})"

    cv2.rectangle(vis, (x1, y1), (x2, y2), border_color, 2)

    # Corner accents
    corner = min(24, max(10, (x2 - x1) // 10))
    for cx, cy, dx, dy in [
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ]:
        cv2.line(vis, (cx, cy), (cx + dx * corner, cy), border_color, 4)
        cv2.line(vis, (cx, cy), (cx, cy + dy * corner), border_color, 4)

    # Top status bar
    cv2.rectangle(vis, (0, 0), (w, 42), (18, 24, 34), -1)
    top_info = f"ROI: {roi_name} | OpenCV Prep: {'ON' if use_prep else 'OFF'} | Auto: {'ON' if auto_capture else 'OFF'}"
    cv2.putText(vis, top_info, (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.putText(vis, hud_label, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.48, border_color, 1, cv2.LINE_AA)

    # Stability bar above bottom HUD
    bar_y1 = h - 38
    bar_y2 = h - 30
    cv2.rectangle(vis, (12, bar_y1), (w - 12, bar_y2), (51, 65, 85), -1)
    fill_w = int(((w - 24) * max(0, min(100, stability_pct))) / 100.0)
    if fill_w > 0:
        cv2.rectangle(vis, (12, bar_y1), (12 + fill_w, bar_y2), border_color, -1)

    # Bottom keyboard shortcuts HUD
    cv2.rectangle(vis, (0, h - 26), (w, h), (18, 24, 34), -1)
    hint = "[SPACE] Scan | [P] Prep | [A] Auto | [R] Reset Kunci | [C] ROI | [S] Simpan | [Q] Keluar"
    cv2.putText(vis, hint, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (186, 230, 253), 1, cv2.LINE_AA)
    return vis


def _capture_best_burst_bytes(
    cap: cv2.VideoCapture,
    processor: Any,
    roi: NormalizedROI,
    fallback_frame: np.ndarray,
) -> bytes:
    """Mengambil 3 frame cepat berurutan dan memilih yang paling tajam di area ROI."""
    best_frame = fallback_frame
    best_sharp = -1.0

    for idx in range(BURST_COUNT):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            crop = processor.crop_normalized_roi(frame, roi)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if sharp > best_sharp:
                best_sharp = sharp
                best_frame = frame
        if idx < BURST_COUNT - 1:
            time.sleep(BURST_DELAY_SEC)

    ok_enc, buf = cv2.imencode(".jpg", best_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok_enc:
        raise RuntimeError("Gagal mengenkode frame kamera.")
    return buf.tobytes()


def run_realtime_camera(
    camera_source: str = "0",
    use_prep: bool = True,
    auto_capture: bool = True,
) -> None:
    """Menjalankan mode Kamera Real-Time langsung melalui jendela OpenCV."""
    _print_header("MODE 1: KAMERA REAL-TIME (OpenCV Window + EasyOCR)")
    src: str | int = int(camera_source) if camera_source.isdigit() else camera_source

    print(f"Membuka kamera ({src}) dan menyiapkan model EasyOCR...")
    processor = get_processor()
    processor.get_reader()
    session_id = "terminal_cam"
    processor.reset_session(session_id)

    cap = _open_video_capture(src)
    if not cap.isOpened():
        print(f"[GAGAL] Kamera '{camera_source}' tidak dapat dibuka. Pastikan webcam terhubung / tidak dipakai aplikasi lain.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Kamera aktif! Kontrol keyboard di jendela OpenCV:")
    print("  SPACE   : Scan / terjemahkan area ROI sekarang")
    print("  P       : Toggle Preprocessing OpenCV (ON / OFF)")
    print("  A       : Toggle Auto-Capture Sensor Stabilitas (ON / OFF)")
    print("  R       : Reset Kunci Sensor untuk tulisan berikutnya")
    print("  C       : Ganti ukuran kotak ROI")
    print("  S       : Simpan hasil teks terakhir ke file .txt")
    print("  Q / ESC : Keluar dari mode kamera\n")

    cam_win = "Kamera Real-Time - OpenCV + EasyOCR"
    res_win = "Hasil Deteksi Kamera (Tahap 5)"
    cv2.namedWindow(cam_win, cv2.WINDOW_NORMAL)

    roi_idx = 0
    locked = False
    stable_start: Optional[float] = None
    grace_ticks = 0
    last_focus_check = 0.0
    last_telemetry: Dict[str, Any] = {
        "sharpness_score": 0.0,
        "is_sharp": False,
        "is_still": False,
        "is_stable": False,
        "status_text": "Menunggu frame...",
    }
    stability_pct = 0
    latest_text = ""

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[PERINGATAN] Frame kamera tidak diterima.")
                break

            roi_name, roi_tuple = ROI_PRESETS[roi_idx]
            now = time.monotonic()
            trigger_capture = False

            if (now - last_focus_check) >= 0.14:
                last_focus_check = now
                ok_jpg, jpg_buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok_jpg:
                    last_telemetry = processor.check_frame_focus_and_stability(
                        jpg_buf.tobytes(), session_id=session_id, roi=roi_tuple
                    )

                    if auto_capture and not locked:
                        if last_telemetry["is_stable"]:
                            grace_ticks = 0
                            if stable_start is None:
                                stable_start = now
                            elapsed_hold = now - stable_start
                            stability_pct = int(min(100.0, (elapsed_hold / AUTO_HOLD_DURATION_SEC) * 100.0))
                            if stability_pct >= 100:
                                trigger_capture = True
                        else:
                            if stable_start is not None and grace_ticks < MICRO_JITTER_GRACE_TICKS:
                                grace_ticks += 1
                            else:
                                stable_start = None
                                grace_ticks = 0
                                stability_pct = 0
                    elif locked:
                        stability_pct = 100

            hud_frame = _draw_camera_hud(
                frame_bgr=frame,
                roi=roi_tuple,
                roi_name=roi_name,
                use_prep=use_prep,
                auto_capture=auto_capture,
                locked=locked,
                stability_pct=stability_pct,
                status_text=str(last_telemetry.get("status_text", "")),
                sharpness_score=float(last_telemetry.get("sharpness_score", 0.0)),
                is_sharp=bool(last_telemetry.get("is_sharp", False)),
                is_still=bool(last_telemetry.get("is_still", False)),
            )
            cv2.imshow(cam_win, hud_frame)

            key = cv2.waitKey(15) & 0xFF
            try:
                if cv2.getWindowProperty(cam_win, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

            if key in (27, ord("q"), ord("Q")):
                break
            elif key == 32:  # SPACE
                trigger_capture = True
            elif key in (ord("p"), ord("P")):
                use_prep = not use_prep
                print(f"[INFO] Preprocessing OpenCV: {'ON' if use_prep else 'OFF'}")
            elif key in (ord("a"), ord("A")):
                auto_capture = not auto_capture
                stable_start = None
                stability_pct = 0
                print(f"[INFO] Auto-Capture Sensor: {'ON' if auto_capture else 'OFF'}")
            elif key in (ord("r"), ord("R")):
                locked = False
                stable_start = None
                grace_ticks = 0
                stability_pct = 0
                processor.reset_session(session_id)
                print("[INFO] Sensor di-reset. Arahkan kertas tulisan ke kotak ROI.")
            elif key in (ord("c"), ord("C")):
                roi_idx = (roi_idx + 1) % len(ROI_PRESETS)
                stable_start = None
                stability_pct = 0
                processor.reset_session(session_id)
                print(f"[INFO] ROI diubah ke: {ROI_PRESETS[roi_idx][0]}")
            elif key in (ord("s"), ord("S")):
                if latest_text:
                    saved = _save_text_output(latest_text, "hasil_kamera")
                    print(f"[TERSIMPAN] Teks terakhir disimpan ke: {saved}")
                else:
                    print("[INFO] Belum ada teks hasil scan untuk disimpan.")

            if trigger_capture:
                print("\n[SCAN] Mengambil burst frame terbaik & memproses OpenCV + EasyOCR...")
                burst_bytes = _capture_best_burst_bytes(cap, processor, roi_tuple, frame)
                res = processor.process_image(
                    burst_bytes,
                    use_preprocessing=use_prep,
                    roi=roi_tuple,
                    encode_stages=False,
                    return_cv_stages=True,
                )
                latest_text = str(res.get("text") or "").strip()
                _print_ocr_result(res, label="HASIL KAMERA REAL-TIME")

                cv_stages = res.get("cv_stages") or []
                if len(cv_stages) >= 5 and cv_stages[4].get("image") is not None:
                    cv2.namedWindow(res_win, cv2.WINDOW_NORMAL)
                    cv2.imshow(res_win, cv_stages[4]["image"])

                if auto_capture:
                    locked = True
                    stability_pct = 100
                    stable_start = None
                else:
                    stability_pct = 0
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _pick_image_interactive() -> Optional[Path]:
    """Meminta path file gambar dari terminal atau memilih cepat dari dataset_uji/."""
    print("\nMasukkan path lengkap file gambar (atau nama file di dataset_uji/).")
    print("Ketik 'list' untuk melihat 15 contoh di dataset_uji/, atau kosongkan untuk batal:")
    while True:
        raw = input("Path / nama gambar > ").strip().strip('"').strip("'")
        if not raw:
            return None
        if raw.lower() == "list":
            if DATASET_DIR.exists():
                samples = sorted(
                    (
                        p.name
                        for p in DATASET_DIR.iterdir()
                        if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
                    ),
                    key=str.lower,
                )[:15]
                print("\nContoh berkas di dataset_uji/ (15 teratas):")
                for idx, name in enumerate(samples, start=1):
                    print(f"  {idx:2d}. {name}")
            else:
                print("Folder dataset_uji/ belum tersedia.")
            continue

        direct_path = Path(raw)
        if direct_path.is_file():
            return direct_path

        in_dataset = DATASET_DIR / raw
        if in_dataset.is_file():
            return in_dataset

        print(f"[TIDAK DITEMUKAN] File '{raw}' tidak ada. Coba lagi atau tekan Enter untuk batal.")


def run_static_image(
    image_path: Optional[Path] = None,
    use_prep: bool = True,
    compare: bool = False,
    show_gui: bool = True,
    save_path: Optional[Path] = None,
) -> None:
    """Menjalankan penerjemahan citra statis beserta perbandingan OFF vs ON & grid OpenCV."""
    _print_header("MODE 2: CITRA STATIS (OpenCV Preprocessing + EasyOCR)")
    target = image_path or _pick_image_interactive()
    if target is None:
        return
    if not target.is_file():
        print(f"[ERROR] File tidak ditemukan: {target}")
        return

    if image_path is None:
        print("\nPilih mode pemrosesan:")
        print("  1. Preprocessing OpenCV ON (Rekomendasi)")
        print("  2. Preprocessing OpenCV OFF (EasyOCR Mentah)")
        print("  3. Bandingkan OFF vs ON")
        mode_choice = input("Pilihan [1/2/3, default=3] > ").strip() or "3"
        if mode_choice == "2":
            use_prep = False
            compare = False
        elif mode_choice == "3":
            use_prep = True
            compare = True
        else:
            use_prep = True
            compare = False

    image_bytes = target.read_bytes()
    txt_pair = target.with_suffix(".txt")
    ground_truth = txt_pair.read_text(encoding="utf-8", errors="replace").strip() if txt_pair.is_file() else None

    print(f"\nMemproses: {target.name} ({round(len(image_bytes) / 1024.0, 1)} KB)...")
    processor = get_processor()

    if compare:
        res_off = processor.process_image(
            image_bytes, use_preprocessing=False, roi=None, encode_stages=False, return_cv_stages=False
        )
        res_on = processor.process_image(
            image_bytes, use_preprocessing=True, roi=None, encode_stages=False, return_cv_stages=show_gui
        )
        _print_ocr_result(res_off, label="HASIL MODE OFF (TANPA OPENCV)", ground_truth=ground_truth)
        _print_ocr_result(res_on, label="HASIL MODE ON (DENGAN OPENCV)", ground_truth=ground_truth)
        primary_res = res_on
    else:
        primary_res = processor.process_image(
            image_bytes,
            use_preprocessing=use_prep,
            roi=None,
            encode_stages=False,
            return_cv_stages=show_gui, 
        )
        _print_ocr_result(
            primary_res,
            label=f"HASIL CITRA STATIS ({'OPENCV ON' if use_prep else 'OPENCV OFF'})",
            ground_truth=ground_truth,
        )

    final_text = str(primary_res.get("text") or "").strip()
    if save_path is not None:
        save_path.write_text(final_text + "\n", encoding="utf-8")
        print(f"[TERSIMPAN] Teks hasil disimpan ke: {save_path}")

    if show_gui and primary_res.get("cv_stages"):
        collage = build_stages_collage(primary_res["cv_stages"])
        win_name = f"Tahapan OpenCV - {target.name}"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.imshow(win_name, collage)
        print("Jendela tahapan OpenCV dibuka. Tekan [S] untuk simpan teks atau [Q/ESC/SPACE] untuk menutup.")
        _wait_window_or_save(win_name, final_text)


def run_dataset_evaluation(limit: Optional[int] = None) -> None:
    """Menjalankan evaluasi akurasi OFF vs ON pada pasangan gambar & .txt di dataset_uji/."""
    _print_header("MODE 3: EVALUASI DATASET (OFF vs ON)")
    pairs = collect_dataset_pairs(DATASET_DIR, warn_unpaired=False)
    if not pairs:
        print(f"Belum ada pasangan gambar & .txt di {DATASET_DIR}.")
        return

    print(f"Tersedia {len(pairs)} pasangan gambar + .txt di {DATASET_DIR}.")
    if limit is None:
        raw_lim = input(
            f"Jumlah sampel untuk diuji (mis. 20 untuk cepat, atau ketik 'semua' untuk {len(pairs)}) [default=20] > "
        ).strip().lower()
        if raw_lim in ("", "20"):
            limit = min(20, len(pairs))
        elif raw_lim in ("semua", "all"):
            limit = None
        else:
            try:
                limit = max(1, int(raw_lim))
            except ValueError:
                print("[ERROR] Input angka tidak valid, memakai default 20 sampel.")
                limit = min(20, len(pairs))

    target_n = len(pairs) if limit is None else min(len(pairs), limit)
    print(f"\nMenjalankan evaluasi OpenCV OFF vs ON pada {target_n} citra uji...\n")
    result = evaluate_dataset(DATASET_DIR, OUTPUT_CSV, verbose=True, max_samples=limit)
    print_summary(result["row_objects"])


def run_dataset_manager() -> None:
    """Menu terminal untuk melihat statistik & menambah sampel ke dataset_uji/."""
    _print_header("MODE 4: KELOLA & TAMBAH DATASET (dataset_uji/)")
    stats = _dataset_stats(DATASET_DIR)
    print(f"Lokasi folder : {DATASET_DIR}")
    print(f"Total gambar  : {stats['total_images']} (IAM-line: {stats['iam']}, Sintetis: {stats['sampel']}, Publik: {stats['publik']}, Lainnya: {stats['lainnya']})")
    print(f"Total .txt    : {stats['total_txt']}")

    print("\nPilihan aksi:")
    print("  1. Buat 5 sampel awal (buat_sampel_awal.py)")
    print("  2. Generate 300 sampel sintetis + 4 gambar publik GitHub")
    print("  3. Unduh/tambah sampel tulisan tangan nyata Teklia/IAM-line (Hugging Face)")
    print("  0. Kembali ke menu utama")

    choice = input("Pilih [0-3] > ").strip()
    if choice == "1":
        generate_samples(verbose=True)
    elif choice == "2":
        generate_mass_dataset(count=300, include_public=True, verbose=True)
    elif choice == "3":
        raw_n = input("Jumlah sampel IAM-line yang ingin diambil [default=5500] > ").strip()
        target_n = 5500
        if raw_n:
            try:
                target_n = max(1, int(raw_n))
            except ValueError:
                print("[ERROR] Jumlah tidak valid.")
                return
        download_iam_line_samples(target_count=target_n, dataset_dir=DATASET_DIR, verbose=True)


def run_interactive_menu() -> None:
    """Menu interaktif utama saat `python main.py` dijalankan dari terminal."""
    while True:
        stats = _dataset_stats(DATASET_DIR)
        _print_header(
            "SISTEM PENERJEMAH TULISAN TANGAN - MODE TERMINAL (OPENCV + EASYOCR)"
        )
        print(
            f"Dataset aktif : {stats['total_images']} gambar & {stats['total_txt']} .txt di {DATASET_DIR.name}/"
        )
        print("Pilih Mode:")
        print("  1. Kamera Real-Time (Jendela OpenCV + Sensor Stabilitas & Auto-Capture)")
        print("  2. Terjemahkan Gambar Statis (File / dataset_uji/ + Grid 5 Tahap OpenCV)")
        print("  3. Evaluasi Dataset (Bandingkan OpenCV OFF vs ON + Ekspor CSV)")
        print("  4. Kelola / Tambah Dataset (Sintetis & Teklia/IAM-line)")
        print("  0. Keluar")

        choice = input("\nMasukkan pilihan [0-4] > ").strip()
        if choice == "1":
            cam_src = input("Sumber kamera (tekan Enter untuk webcam 0, atau masukkan URL/indeks) > ").strip() or "0"
            run_realtime_camera(camera_source=cam_src, use_prep=True, auto_capture=True)
        elif choice == "2":
            run_static_image(show_gui=True)
        elif choice == "3":
            run_dataset_evaluation(limit=None)
        elif choice == "4":
            run_dataset_manager()
        elif choice == "0":
            print("Selesai. Sampai jumpa!")
            break
        else:
            print("[PERINGATAN] Pilihan tidak dikenali. Pilih angka 0 sampai 4.")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aplikasi terminal OpenCV + EasyOCR penerjemah tulisan tangan."
    )
    parser.add_argument("--camera", action="store_true", help="Langsung jalankan mode Kamera Real-Time.")
    parser.add_argument("--source", type=str, default="0", help="Indeks kamera (0) atau URL video stream.")
    parser.add_argument("--image", type=str, default=None, help="Path file gambar statis untuk diterjemahkan.")
    parser.add_argument("--compare", action="store_true", help="Bandingkan hasil OpenCV OFF vs ON pada gambar statis.")
    parser.add_argument("--no-prep", action="store_true", help="Nonaktifkan preprocessing OpenCV.")
    parser.add_argument("--no-auto", action="store_true", help="Matikan auto-capture sensor stabilitas kamera.")
    parser.add_argument("--no-gui", action="store_true", help="Jangan tampilkan jendela cv2.imshow (output teks terminal saja).")
    parser.add_argument("--save", type=str, default=None, help="Simpan teks hasil terjemahan gambar statis ke file .txt.")
    parser.add_argument("--eval", action="store_true", help="Jalankan evaluasi dataset OFF vs ON.")
    parser.add_argument("--limit", type=int, default=None, help="Batasi jumlah sampel pada --eval (mis. 20).")
    parser.add_argument("--dataset-info", action="store_true", help="Tampilkan ringkasan isi folder dataset_uji/.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.dataset_info:
        stats = _dataset_stats(DATASET_DIR)
        print(f"Dataset dir  : {DATASET_DIR}")
        print(f"Total gambar : {stats['total_images']} (IAM-line: {stats['iam']}, Sintetis: {stats['sampel']}, Publik: {stats['publik']}, Lainnya: {stats['lainnya']})")
        print(f"Total .txt   : {stats['total_txt']}")
        return

    if args.camera:
        run_realtime_camera(
            camera_source=args.source,
            use_prep=not args.no_prep,
            auto_capture=not args.no_auto,
        )
        return

    if args.image is not None:
        img_path = Path(args.image)
        if not img_path.is_file() and (DATASET_DIR / args.image).is_file():
            img_path = DATASET_DIR / args.image
        run_static_image(
            image_path=img_path,
            use_prep=not args.no_prep,
            compare=args.compare,
            show_gui=not args.no_gui,
            save_path=Path(args.save) if args.save else None,
        )
        return

    if args.eval:
        run_dataset_evaluation(limit=args.limit)
        return

    run_interactive_menu()


if __name__ == "__main__":
    main()
