"""Generator dataset uji sintetis berdistorsi elastis + pengunduh dataset publik & Teklia/IAM-line."""

from __future__ import annotations

import argparse
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_uji"
WINDOWS_FONTS_DIR = Path(r"C:\Windows\Fonts")

# Prioritas nama font bergaya tulisan tangan / kasual di Windows
PREFERRED_HANDWRITING_KEYWORDS = (
    "inkfree",
    "segoepr",
    "segoesc",
    "bradhitc",
    "mvboli",
    "itckrist",
    "kristen",
    "gabriola",
    "pristina",
    "comic",
)

# 90+ variasi kalimat catatan kuliah & umum Bahasa Indonesia dan Inggris
LECTURE_SENTENCES: List[str] = [
    "Catatan kuliah pengolahan citra digital hari ini.",
    "Gaussian blur dipakai untuk meredam noise latar.",
    "Metode thresholding memisahkan objek dan latar belakang.",
    "Operasi morfologi closing menyambungkan goresan terputus.",
    "Deteksi tepi Laplacian mengukur ketajaman fokus kamera.",
    "CLAHE meningkatkan kontras lokal tanpa merusak detail.",
    "Normalisasi pembagian efektif menghilangkan bayangan kertas.",
    "EasyOCR mendukung pengenalan teks Indonesia dan Inggris.",
    "FastAPI menangani permintaan gambar secara asinkron.",
    "Region of Interest membatasi area fokus pemrosesan citra.",
    "Evaluasi akurasi karakter dihitung dengan SequenceMatcher.",
    "Character Error Rate mengukur tingkat kesalahan pembacaan.",
    "Jadwal bimbingan tugas akhir pukul sepuluh pagi.",
    "Praktikum visi komputer membahas segmentasi dan kontur.",
    "Tulisan tangan miring diluruskan memakai minAreaRect.",
    "Kamera real-time memantau kestabilan frame setiap detik.",
    "Pipeline prapemrosesan meningkatkan confidence score OCR.",
    "Pengujian dilakukan pada kertas buku tulis bergaris.",
    "Pencahayaan tidak merata sering menurunkan akurasi OCR.",
    "Hasil terjemahan teks digital dapat diekspor ke CSV.",
    "Algoritma pencarian terpendek Dijkstra pada graf berbobot.",
    "Struktur data pohon biner digunakan untuk indeks cepat.",
    "Basis data relasional menjaga integritas kunci utama.",
    "Protokol HTTPS wajib dipakai agar kamera HP diizinkan.",
    "WebSocket mengirimkan stream video dari ponsel ke laptop.",
    "Model pembelajaran mesin memerlukan dataset uji seimbang.",
    "Ekstraksi fitur tekstur membantu klasifikasi dokumen.",
    "Filter bilateral menghaluskan permukaan tanpa mengaburkan tepi.",
    "Transformasi afin memutar citra berdasarkan sudut miring.",
    "Padding putih di tepi mencegah huruf terpotong saat OCR.",
    "Ujian tengah semester dilaksanakan pada hari Senin.",
    "Ringkasan materi jaringan saraf tiruan dan konvolusi.",
    "Catatan rapat koordinasi tim proyek perangkat lunak.",
    "Daftar tugas: perbaiki akurasi dan uji seratus gambar.",
    "Kualitas lensa kamera memengaruhi ketajaman goresan pena.",
    "Proyeksi horizontal memisahkan baris tulisan secara otomatis.",
    "Connected components menghapus bintik kotoran kecil kertas.",
    "Koreksi ejaan memakai kamus kata bahasa Indonesia.",
    "Catatan praktikum minggu ke-8: deteksi tulisan tangan.",
    "Latihan soal sistem cerdas dan pengolahan citra lanjut.",
    "Simulasi tulisan terburu-buru dengan distorsi gelombang acak.",
    "Setiap baris tulisan dipotong lalu dinormalisasi tingginya.",
    "Pulpen tipis berlatar bayangan gelap perlu penajaman kontras.",
    "Angka dan huruf dipisahkan agar nominal harga tidak berubah.",
    "Hasil pengenalan teks dapat disunting sebelum diunduh.",
    "Pengambilan gambar otomatis aktif saat kamera stabil satu detik.",
    "Garis tepi merah pada buku tulis tidak mengganggu pembacaan.",
    "Pembersihan bintik debu menjaga huruf tipis tetap utuh.",
    "Kehadiran praktikum wajib dicatat pada lembar evaluasi.",
    "Metode perbandingan ON dan OFF menunjukkan peningkatan hasil.",
    "Computer vision transforms handwritten notes into text.",
    "Adaptive thresholding works well under uneven lighting.",
    "Morphological closing reconnects broken pen ink strokes.",
    "Deep learning OCR recognizes Indonesian and English words.",
    "Image preprocessing improves recognition confidence score.",
    "Laplacian variance detects camera focus stability.",
    "Auto deskew aligns tilted handwriting lines cleanly.",
    "White border padding prevents edge character clipping.",
    "Batch evaluation compares raw input against OpenCV mode.",
    "Weekly lab report on digital image filtering methods.",
    "Meeting notes: test mobile camera via QR code scan.",
    "Optical character recognition pipeline with FastAPI backend.",
    "Gaussian smoothing estimates background illumination gradient.",
    "Contrast enhancement clarifies faded ballpoint pen ink.",
    "System architecture connects browser client to Python API.",
    "Linear algebra review: eigenvalues and matrix transpose.",
    "Probability theory covers Bayes rule and distributions.",
    "Software engineering sprint review starts at 09:30 AM.",
    "Operating systems lecture: process scheduling and threads.",
    "Database normalization reduces redundancy to third normal form.",
    "Final project deadline: submit report and CSV results.",
    "Testing handwritten samples with tilted baseline jitter.",
    "Data augmentation simulates real notebook paper shadows.",
    "Horizontal projection profile segments multi-line notes.",
    "Connected component filtering removes small paper dust noise.",
    "Dictionary post-processing corrects minor spelling errors.",
    "Resizing text lines proportionally clarifies cursive letters.",
    "Dual check OCR selects the highest confidence candidate.",
    "Mobile camera streaming runs securely over HTTPS connection.",
    "Region of interest crop excludes surrounding table objects.",
    "Research summary: handwritten text translation evaluation.",
    "Fast note taking often leaves thin faded ink strokes.",
    "Elastic wave remapping creates natural letter variations.",
    "Average similarity improved after line removal filtering.",
    "Check spelling mistakes against Indonesian word list.",
    "Exporting CSV table results for chapter four analysis.",
    "Keep pure numbers such as 2026 and 100 percent unchanged.",
    "Bilateral filter preserves crisp edges on paper grain.",
    "Practice coding exercises every Tuesday afternoon at 14:00.",
    "Neural networks extract features from noisy scanned pages.",
]

# Sumber dataset tulisan tangan nyata skala besar (MIT License, Open Access): Teklia/IAM-line
IAM_LINE_DATASET_PAGE = "https://huggingface.co/datasets/Teklia/IAM-line"
IAM_LINE_PARQUET_URLS: Dict[str, str] = {
    "train": "https://huggingface.co/api/datasets/Teklia/IAM-line/parquet/default/train/0.parquet",
    "validation": "https://huggingface.co/api/datasets/Teklia/IAM-line/parquet/default/validation/0.parquet",
    "test": "https://huggingface.co/api/datasets/Teklia/IAM-line/parquet/default/test/0.parquet",
}

# Sampel gambar publik GitHub (dengan fallback aman jika offline)
PUBLIC_SAMPLE_SOURCES: List[Tuple[str, str, str]] = [
    (
        "publik_01.jpg",
        "https://raw.githubusercontent.com/JaidedAI/EasyOCR/master/examples/english.png",
        "Reduce your risk of coronavirus infection: Clean hands with soap and water or alcohol-based hand rub Cover nose and mouth when coughing and sneezing with tissue or flexed elbow Avoid close contact with anyone with cold or flu-like symptoms Thoroughly cook meat and eggs No unprotected contact with live wild or farm animals",
    ),
    (
        "publik_02.jpg",
        "https://raw.githubusercontent.com/clovaai/deep-text-recognition-benchmark/master/demo_image/demo_1.png",
        "Available",
    ),
    (
        "publik_03.jpg",
        "https://raw.githubusercontent.com/clovaai/deep-text-recognition-benchmark/master/demo_image/demo_4.png",
        "TOWARDS",
    ),
    (
        "publik_04.jpg",
        "https://raw.githubusercontent.com/clovaai/deep-text-recognition-benchmark/master/demo_image/demo_3.png",
        "London",
    ),
]


def scan_handwriting_fonts() -> List[Tuple[Path, int]]:
    """Memindai C:\\Windows\\Fonts dan mengembalikan daftar (path_font, ukuran_ideal)."""
    preferred: List[Tuple[Path, int]] = []
    fallback: List[Tuple[Path, int]] = []

    if WINDOWS_FONTS_DIR.exists():
        all_ttf = sorted(
            (
                p
                for p in WINDOWS_FONTS_DIR.iterdir()
                if p.is_file() and p.suffix.lower() in {".ttf", ".otf"}
            ),
            key=lambda p: p.name.lower(),
        )
        for font_path in all_ttf:
            stem = font_path.stem.lower()
            if any(k in stem for k in PREFERRED_HANDWRITING_KEYWORDS):
                if any(s in stem for s in ("gabriola", "pristina")):
                    ideal_size = 50
                elif "segoesc" in stem or "inkfree" in stem:
                    ideal_size = 42
                else:
                    ideal_size = 38
                try:
                    ImageFont.truetype(str(font_path), size=ideal_size)
                    preferred.append((font_path, ideal_size))
                except OSError:
                    continue
            elif stem in {"arial", "calibri", "tahoma", "verdana", "cour"}:
                try:
                    ImageFont.truetype(str(font_path), size=36)
                    fallback.append((font_path, 36))
                except OSError:
                    continue

    return preferred if preferred else fallback


def _load_font_entry(
    font_pool: List[Tuple[Path, int]], rng: np.random.Generator
) -> Tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, int]:
    if font_pool:
        idx = int(rng.integers(0, len(font_pool)))
        font_path, base_size = font_pool[idx]
        size = int(base_size + rng.integers(-3, 5))
        try:
            return ImageFont.truetype(str(font_path), size=size), size
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=36), 36
    except TypeError:
        return ImageFont.load_default(), 36


def _apply_elastic_distortion(
    image: np.ndarray,
    rng: np.random.Generator,
    border_bgr: Tuple[int, int, int],
    strength: float = 1.0,
) -> np.ndarray:
    """Transformasi gelombang sinus + perpindahan acak memakai cv2.remap agar huruf tidak kaku."""
    h, w = image.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )

    freq_x = float(rng.uniform(0.032, 0.068))
    freq_y = float(rng.uniform(0.045, 0.095))
    phase_x = float(rng.uniform(0, 2.0 * np.pi))
    phase_y = float(rng.uniform(0, 2.0 * np.pi))

    amp_x = float(rng.uniform(1.0, 2.3)) * strength
    amp_y = float(rng.uniform(1.2, 2.6)) * strength

    # Gelombang sinus + bidang acak terhaluskan untuk variasi tiap huruf alami
    local_dx = cv2.GaussianBlur(
        rng.normal(0.0, 2.2 * strength, size=(h, w)).astype(np.float32),
        (17, 17),
        5.0,
    )
    local_dy = cv2.GaussianBlur(
        rng.normal(0.0, 2.2 * strength, size=(h, w)).astype(np.float32),
        (17, 17),
        5.0,
    )

    map_x = grid_x + (amp_x * np.sin(freq_x * grid_y + phase_x)) + local_dx
    map_y = grid_y + (amp_y * np.sin(freq_y * grid_x + phase_y)) + local_dy

    return cv2.remap(
        image,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_bgr,
    )


def _apply_corner_shadow(
    image: np.ndarray, rng: np.random.Generator, dark_range: Tuple[float, float]
) -> np.ndarray:
    """Memberikan efek bayangan gelap miring di salah satu sudut/sisi kertas."""
    h, w = image.shape[:2]
    dark_factor = float(rng.uniform(*dark_range))
    corner_mode = int(rng.integers(0, 4))

    gx = np.linspace(1.0, dark_factor, w, dtype=np.float32)
    gy = np.linspace(1.0, min(1.0, dark_factor + 0.14), h, dtype=np.float32)
    if corner_mode in (1, 3):
        gx = gx[::-1]
    if corner_mode in (2, 3):
        gy = gy[::-1]

    mask = np.outer(gy, gx)
    mask = np.clip(mask ** 1.15, dark_factor, 1.0)[:, :, np.newaxis]
    return np.clip(image.astype(np.float32) * mask, 0, 255).astype(np.uint8)


def _apply_motion_blur(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Memberikan efek sedikit blur gerakan atau kamera kurang tajam."""
    if int(rng.integers(0, 2)) == 0:
        kernel = np.zeros((3, 3), dtype=np.float32)
        if int(rng.integers(0, 2)) == 0:
            kernel[1, :] = 1.0 / 3.0
        else:
            np.fill_diagonal(kernel, 1.0 / 3.0)
        return cv2.filter2D(image, -1, kernel)
    return cv2.GaussianBlur(image, (3, 3), 0.75)


def _apply_paper_noise(
    image: np.ndarray,
    rng: np.random.Generator,
    add_speckles: bool,
    sigma_range: Tuple[float, float] = (2.0, 4.5),
    speckle_density: Tuple[float, float] = (0.001, 0.0032),
) -> np.ndarray:
    """Menambahkan tekstur serat kertas serta bintik noise acak realistis."""
    sigma = float(rng.uniform(*sigma_range))
    grain = rng.normal(0.0, sigma, size=image.shape).astype(np.float32)
    out = np.clip(image.astype(np.float32) + grain, 0, 255).astype(np.uint8)

    if add_speckles:
        h, w = out.shape[:2]
        n_specks = int(h * w * float(rng.uniform(*speckle_density)))
        yp = rng.integers(0, h, size=n_specks)
        xp = rng.integers(0, w, size=n_specks)
        speck_v = int(rng.integers(65, 118))
        out[yp, xp] = (speck_v, speck_v, speck_v + 4)
    return out


def _render_sample_by_category(
    lines: List[str],
    category: str,
    font_pool: List[Tuple[Path, int]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Merender citra sesuai 5 kategori gangguan dunia nyata (A, B, C, D, E)."""
    font, font_size = _load_font_entry(font_pool, rng)
    num_lines = len(lines)

    # Jarak baris dan kata tergantung kategori (Kategori E lebih rapat)
    if category == "E":
        line_step = font_size + int(rng.integers(14, 21))
        word_gap_range = (0.18, 0.28)
    else:
        line_step = font_size + int(rng.integers(24, 34))
        word_gap_range = (0.28, 0.42)

    height = max(230, 115 + num_lines * line_step)

    probe_img = Image.new("RGB", (10, 10))
    probe_draw = ImageDraw.Draw(probe_img)
    rendered_lines: List[List[Tuple[str, int, int]]] = []
    max_x = 1040

    y_cursor = 54
    for line in lines:
        x_cursor = int(rng.integers(68, 96))
        word_placements: List[Tuple[str, int, int]] = []
        jitter_amp = 7 if category in {"A", "B"} else 5
        for word in line.split(" "):
            if not word:
                continue
            jitter_y = int(rng.integers(-jitter_amp, jitter_amp + 1))
            word_bbox = probe_draw.textbbox((0, 0), word, font=font)
            word_w = max(8, word_bbox[2] - word_bbox[0])
            word_placements.append((word, x_cursor, y_cursor + jitter_y))
            x_cursor += word_w + int(font_size * float(rng.uniform(*word_gap_range)))
        max_x = max(max_x, x_cursor + 70)
        rendered_lines.append(word_placements)
        y_cursor += line_step

    width = min(1850, max(1120, max_x))

    # Warna kertas HVS putih/krem pudar
    if category == "C":
        base_v = int(rng.integers(205, 232))  # Kertas pencahayaan lebih redup
    else:
        base_v = int(rng.integers(230, 248))
    bg_color = (base_v, base_v - int(rng.integers(0, 5)), base_v - int(rng.integers(3, 12)))

    # Warna tinta pulpen disesuaikan dengan kategori
    if category == "D":
        # Tinta pulpen tipis / pudar
        g = int(rng.integers(100, 142))
        ink_color = (g, g + 4, g + 12)
    elif int(rng.integers(0, 2)) == 0:
        # Pulpen biru
        ink_color = (
            int(rng.integers(22, 60)),
            int(rng.integers(44, 92)),
            int(rng.integers(125, 185)),
        )
    else:
        # Pulpen hitam
        g = int(rng.integers(20, 62))
        ink_color = (g, g + 2, g + 6)

    # Render tulisan dulu pada layer terpisah untuk mendukung variasi ketebalan & remap elastis bersih
    pil_bg = Image.new("RGB", (width, height), color=bg_color)
    draw_bg = ImageDraw.Draw(pil_bg)

    use_lined_notebook = category == "B" or (category == "C" and float(rng.random()) < 0.5)
    if use_lined_notebook:
        margin_x = int(rng.integers(48, 66))
        draw_bg.line([(margin_x, 0), (margin_x, height)], fill=(216, 132, 142), width=2)
        rule_color = (
            int(rng.integers(178, 202)),
            int(rng.integers(200, 222)),
            int(rng.integers(224, 240)),
        )
        for ry in range(66, height - 18, line_step):
            draw_bg.line([(0, ry), (width, ry)], fill=rule_color, width=2)

    # Mask teks pada kanvas terpisah agar garis buku tulis tidak ikut tergelombang berlebihan
    pil_text_mask = Image.new("L", (width, height), color=0)
    draw_mask = ImageDraw.Draw(pil_text_mask)
    for word_placements in rendered_lines:
        for word, wx, wy in word_placements:
            draw_mask.text((wx, wy), word, font=font, fill=255)

    mask_np = np.array(pil_text_mask, dtype=np.uint8)
    mask_np = _apply_elastic_distortion(
        mask_np,
        rng,
        border_bgr=(0, 0, 0),
        strength=1.15 if category in {"A", "B", "E"} else 0.9,
    )

    if category == "E" and int(rng.integers(0, 2)) == 0:
        # Variasi ketebalan tinta pada tulisan rapat
        mask_np = cv2.dilate(mask_np, np.ones((2, 2), np.uint8), iterations=1)

    # Komposisi teks elastis ke atas latar kertas (HVS atau bergaris)
    bg_bgr = cv2.cvtColor(np.array(pil_bg, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ink_bgr = np.array([ink_color[2], ink_color[1], ink_color[0]], dtype=np.float32)
    alpha = (mask_np.astype(np.float32) / 255.0)[:, :, np.newaxis]
    composed = bg_bgr.astype(np.float32) * (1.0 - alpha) + ink_bgr * alpha
    bgr = np.clip(composed, 0, 255).astype(np.uint8)

    # Kemiringan lembar tulisan
    if category == "A":
        tilt_deg = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 7.0))
    elif category in {"B", "C"}:
        tilt_deg = float(rng.uniform(-4.5, 4.5))
    else:
        tilt_deg = float(rng.uniform(-2.5, 2.5))

    if abs(tilt_deg) >= 0.6:
        rot_m = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), tilt_deg, 1.0)
        border_bgr = (bg_color[2], bg_color[1], bg_color[0])
        bgr = cv2.warpAffine(
            bgr,
            rot_m,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_bgr,
        )

    # Gangguan spesifik per kategori
    if category == "C":
        bgr = _apply_corner_shadow(bgr, rng, dark_range=(0.36, 0.58))
        bgr = _apply_paper_noise(bgr, rng, add_speckles=False, sigma_range=(3.0, 5.5))
    elif category == "D":
        if float(rng.random()) < 0.4:
            bgr = _apply_corner_shadow(bgr, rng, dark_range=(0.62, 0.80))
        bgr = _apply_paper_noise(
            bgr,
            rng,
            add_speckles=True,
            sigma_range=(3.0, 5.2),
            speckle_density=(0.0018, 0.0042),
        )
    elif category == "E":
        bgr = _apply_motion_blur(bgr, rng)
        bgr = _apply_paper_noise(bgr, rng, add_speckles=float(rng.random()) < 0.35)
    else:
        if float(rng.random()) < 0.3:
            bgr = _apply_corner_shadow(bgr, rng, dark_range=(0.65, 0.85))
        bgr = _apply_paper_noise(bgr, rng, add_speckles=float(rng.random()) < 0.25)

    return bgr


def download_public_samples(
    dataset_dir: Path = DATASET_DIR, timeout: int = 10, verbose: bool = True
) -> List[Dict[str, str]]:
    """Mengunduh gambar sampel tulisan/teks publik GitHub dengan fallback aman."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[Dict[str, str]] = []

    for filename, url, ground_truth in PUBLIC_SAMPLE_SOURCES:
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0 HandwritingDatasetDownloader"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
            if not raw_bytes:
                continue

            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                continue

            img_path = dataset_dir / filename
            txt_path = img_path.with_suffix(".txt")
            ok = cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 94])
            if not ok:
                continue
            txt_path.write_text(ground_truth.strip(), encoding="utf-8")

            downloaded.append(
                {
                    "image": img_path.name,
                    "txt": txt_path.name,
                    "source_url": url,
                }
            )
            if verbose:
                print(f"[PUBLIK] Berhasil mengunduh {img_path.name} + {txt_path.name}")
        except Exception as exc:
            if verbose:
                print(f"[PUBLIK] Lewati {filename} (offline/gagal unduh: {exc})")
            continue

    return downloaded


def _download_file_stream(url: str, dest_path: Path, timeout: int = 120) -> None:
    """Mengunduh file besar (mis. Parquet Hugging Face) secara streaming."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 HandwritingDatasetDownloader"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest_path.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def download_iam_line_samples(
    target_count: int = 5500,
    dataset_dir: Path = DATASET_DIR,
    splits: Tuple[str, ...] = ("train", "validation"),
    local_parquet_map: Optional[Dict[str, Path]] = None,
    cleanup_temp: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Mengunduh dan mengekstrak ribuan sampel tulisan tangan asli dari Teklia/IAM-line."""
    if target_count <= 0:
        return {"iam_count": 0, "splits_used": {}, "dataset_dir": str(dataset_dir)}

    try:
        import polars as pl
    except ImportError as exc:
        raise RuntimeError(
            "Paket 'polars' diperlukan untuk membaca file Parquet Teklia/IAM-line."
        ) from exc

    dataset_dir.mkdir(parents=True, exist_ok=True)
    local_map = local_parquet_map or {}
    saved_count = 0
    splits_used: Dict[str, int] = {}

    with tempfile.TemporaryDirectory(prefix="iam_line_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        for split_name in splits:
            if saved_count >= target_count:
                break
            url = IAM_LINE_PARQUET_URLS.get(split_name)
            if not url:
                continue

            local_path = local_map.get(split_name)
            created_temp = False
            if local_path is not None and local_path.exists():
                parquet_path = local_path
            else:
                parquet_path = tmp_dir / f"iam_{split_name}.parquet"
                created_temp = True
                if verbose:
                    print(f"[IAM-line] Mengunduh split '{split_name}' dari {url} ...")
                _download_file_stream(url, parquet_path, timeout=180)

            df = pl.read_parquet(parquet_path)
            split_saved = 0

            for row in df.iter_rows(named=True):
                if saved_count >= target_count:
                    break
                text_val = str(row.get("text") or "").strip()
                img_obj = row.get("image")
                img_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else None
                if not text_val or not img_bytes:
                    continue

                arr = np.frombuffer(img_bytes, dtype=np.uint8)
                img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img_bgr is None or img_bgr.size == 0:
                    continue

                saved_count += 1
                split_saved += 1
                stem = f"iam_{saved_count:05d}"
                img_path = dataset_dir / f"{stem}.jpg"
                txt_path = dataset_dir / f"{stem}.txt"

                if not cv2.imwrite(str(img_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    saved_count -= 1
                    split_saved -= 1
                    continue
                txt_path.write_text(text_val, encoding="utf-8")

                if verbose and saved_count % 500 == 0:
                    print(f"[IAM-line] Progres ekstraksi: {saved_count}/{target_count}")

            splits_used[split_name] = split_saved
            if cleanup_temp and created_temp and parquet_path.exists():
                parquet_path.unlink()

    if verbose:
        print(
            f"\n[IAM-line] Selesai mengekstrak {saved_count} sampel tulisan tangan asli "
            f"({splits_used}) ke {dataset_dir}"
        )

    return {
        "iam_count": saved_count,
        "splits_used": splits_used,
        "source_url": IAM_LINE_DATASET_PAGE,
        "dataset_dir": str(dataset_dir),
    }


def generate_mass_dataset(
    count: int = 300,
    include_public: bool = True,
    verbose: bool = True,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Membuat 300+ sampel uji sintetis (5 kategori x 60) + sampel publik di dataset_uji/."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    font_pool = scan_handwriting_fonts()
    rng = np.random.default_rng(seed)

    categories = ("A", "B", "C", "D", "E")
    cat_counts: Dict[str, int] = {c: 0 for c in categories}

    if verbose:
        font_names = sorted({p.name for p, _ in font_pool})
        print(f"Font ditemukan ({len(font_names)}): {', '.join(font_names[:10])}")

    created_synthetic: List[str] = []
    num_sentences = len(LECTURE_SENTENCES)

    for idx in range(1, count + 1):
        # 5 kategori merata: 60 sampel per kategori saat count=300
        category = categories[(idx - 1) * len(categories) // max(1, count)]
        cat_counts[category] += 1

        line_count = int(rng.choice([1, 2, 2, 3]))
        start_idx = (idx * 7 + int(rng.integers(0, num_sentences))) % num_sentences
        selected_lines = [
            LECTURE_SENTENCES[(start_idx + offset) % num_sentences]
            for offset in range(line_count)
        ]

        img_bgr = _render_sample_by_category(selected_lines, category, font_pool, rng)
        stem = f"sampel_{idx:03d}"
        img_path = DATASET_DIR / f"{stem}.jpg"
        txt_path = DATASET_DIR / f"{stem}.txt"

        ok = cv2.imwrite(str(img_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError(f"Gagal menulis gambar uji: {img_path}")
        txt_path.write_text("\n".join(selected_lines), encoding="utf-8")
        created_synthetic.append(img_path.name)

        if verbose and (idx % 60 == 0 or idx == count):
            print(f"Progres generasi sampel sintetis: {idx}/{count} (Kategori {category})")

    downloaded_public: List[Dict[str, str]] = []
    if include_public:
        downloaded_public = download_public_samples(
            DATASET_DIR, timeout=10, verbose=verbose
        )

    total_created = len(created_synthetic) + len(downloaded_public)
    if verbose:
        print(
            f"\nSelesai: {len(created_synthetic)} sampel sintetis {cat_counts} + "
            f"{len(downloaded_public)} sampel publik tersimpan di {DATASET_DIR}"
        )

    return {
        "synthetic_count": len(created_synthetic),
        "public_count": len(downloaded_public),
        "total_created": total_created,
        "category_counts": cat_counts,
        "fonts_used": sorted({p.name for p, _ in font_pool}),
        "dataset_dir": str(DATASET_DIR),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generator dataset sintetis & pengunduh dataset Teklia/IAM-line."
    )
    parser.add_argument("--synthetic", type=int, default=300, help="Jumlah sampel sintetis")
    parser.add_argument("--iam", type=int, default=0, help="Jumlah sampel IAM-line (mis. 5500)")
    parser.add_argument("--no-public", action="store_true", help="Lewati 4 sampel publik GitHub")
    args = parser.parse_args()

    if args.synthetic > 0:
        generate_mass_dataset(count=args.synthetic, include_public=not args.no_public, verbose=True)
    if args.iam > 0:
        download_iam_line_samples(target_count=args.iam, dataset_dir=DATASET_DIR, verbose=True)
