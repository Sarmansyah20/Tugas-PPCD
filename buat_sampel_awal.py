"""Pembuat 5 citra uji sintetis bergaya tulisan tangan beserta kunci jawaban .txt."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_uji"


def load_handwriting_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Memuat font bergaya tulisan tangan (Windows/Linux) dengan fallback aman."""
    candidate_fonts = [
        "segoepr.ttf",
        "C:/Windows/Fonts/segoepr.ttf",
        "segoesc.ttf",
        "C:/Windows/Fonts/segoesc.ttf",
        "comic.ttf",
        "C:/Windows/Fonts/comic.ttf",
        "arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "DejaVuSans.ttf",
    ]
    for font_path in candidate_fonts:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            continue

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_text_canvas(
    lines: List[str],
    size: Tuple[int, int] = (1000, 420),
    bg_color: Tuple[int, int, int] = (244, 241, 234),
    ink_color: Tuple[int, int, int] = (28, 32, 48),
    font_size: int = 44,
    line_spacing: int = 24,
    start_pos: Tuple[int, int] = (65, 85),
    notebook_lines: bool = False,
) -> np.ndarray:
    """Merender teks ke kanvas gambar BGR OpenCV menggunakan Pillow."""
    pil_img = Image.new("RGB", size, color=bg_color)
    draw = ImageDraw.Draw(pil_img)
    font = load_handwriting_font(font_size)

    if notebook_lines:
        # Garis horizontal tipis menyerupai kertas buku tulis
        line_color = (212, 224, 238)
        margin_x = 45
        draw.line([(margin_x, 0), (margin_x, size[1])], fill=(225, 165, 172), width=1)
        for y in range(72, size[1] - 30, 58):
            draw.line([(0, y), (size[0], y)], fill=line_color, width=1)

    x0, y0 = start_pos
    y = y0
    for line in lines:
        draw.text((x0, y), line, font=font, fill=ink_color)
        y += font_size + line_spacing

    rgb_arr = np.array(pil_img, dtype=np.uint8)
    return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)


def add_paper_grain(image: np.ndarray, sigma: float = 4.0, seed: int = 42) -> np.ndarray:
    """Menambahkan tekstur serat kertas ringan."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=image.shape).astype(np.float32)
    out = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def apply_tilt(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Memutar gambar untuk mensimulasikan kemiringan tulisan tangan."""
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    border_val = tuple(int(c) for c in image[0, 0])
    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def apply_side_shadow(image: np.ndarray, dark_factor: float = 0.28) -> np.ndarray:
    """Memberikan efek bayangan gelap miring di salah satu sisi kertas."""
    h, w = image.shape[:2]
    x_grad = np.linspace(1.0, dark_factor, w, dtype=np.float32)
    y_grad = np.linspace(0.95, 0.72, h, dtype=np.float32)
    mask = np.outer(y_grad, x_grad)
    # Perkuat kurva bayangan agar sisi kanan tampak jauh lebih gelap
    mask = np.clip(mask ** 1.25, dark_factor, 1.0)[:, :, np.newaxis]
    shaded = np.clip(image.astype(np.float32) * mask, 0, 255).astype(np.uint8)
    return shaded


def apply_speckle_noise(
    image: np.ndarray, salt_prob: float = 0.008, pepper_prob: float = 0.015, seed: int = 99
) -> np.ndarray:
    """Menambahkan noise bintik (salt & pepper) serta sedikit putus goresan."""
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    h, w = noisy.shape[:2]

    num_salt = int(h * w * salt_prob)
    ys = rng.integers(0, h, size=num_salt)
    xs = rng.integers(0, w, size=num_salt)
    noisy[ys, xs] = (250, 250, 250)

    num_pepper = int(h * w * pepper_prob)
    yp = rng.integers(0, h, size=num_pepper)
    xp = rng.integers(0, w, size=num_pepper)
    noisy[yp, xp] = (25, 25, 30)

    return noisy


def generate_samples(verbose: bool = True) -> List[Dict[str, str]]:
    """Membuat 5 pasangan sampel citra uji dan file teks kunci jawaban."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Sampel 01: Kemiringan teks (skew/tilt)
    text_01 = [
        "Catatan praktikum pengolahan citra digital",
        "menggunakan metode deteksi tepi dan OCR.",
    ]
    img_01 = render_text_canvas(
        text_01,
        size=(1040, 380),
        bg_color=(242, 240, 232),
        ink_color=(25, 30, 50),
        font_size=40,
        start_pos=(70, 115),
    )
    img_01 = apply_tilt(img_01, angle_deg=5.2)
    img_01 = add_paper_grain(img_01, sigma=4.5, seed=101)

    # 2. Sampel 02: Kontras tinta tipis (tinta pudar / pensil tipis)
    text_02 = [
        "Jadwal bimbingan tugas akhir hari Kamis",
        "pukul sepuluh pagi di ruang laboratorium.",
    ]
    img_02 = render_text_canvas(
        text_02,
        size=(1040, 380),
        bg_color=(226, 224, 218),
        ink_color=(182, 186, 194),
        font_size=40,
        start_pos=(65, 110),
    )
    img_02 = add_paper_grain(img_02, sigma=4.0, seed=102)

    # 3. Sampel 03: Efek bayangan gelap di salah satu sisi
    text_03 = [
        "Laporan pengujian sistem penerjemah tulisan",
        "berjalan baik pada pencahayaan tidak merata.",
    ]
    img_03 = render_text_canvas(
        text_03,
        size=(1040, 380),
        bg_color=(245, 242, 236),
        ink_color=(32, 34, 46),
        font_size=40,
        start_pos=(65, 110),
    )
    img_03 = apply_side_shadow(img_03, dark_factor=0.08)
    img_03 = add_paper_grain(img_03, sigma=4.0, seed=103)

    # 4. Sampel 04: Garis horizontal menyerupai buku tulis
    text_04 = [
        "Ringkasan materi kecerdasan buatan",
        "meliputi ekstraksi fitur dan klasifikasi.",
        "Pengujian dilakukan secara bertahap.",
    ]
    img_04 = render_text_canvas(
        text_04,
        size=(1040, 420),
        bg_color=(248, 246, 240),
        ink_color=(24, 34, 72),
        font_size=38,
        line_spacing=20,
        start_pos=(75, 88),
        notebook_lines=True,
    )
    img_04 = add_paper_grain(img_04, sigma=3.5, seed=104)

    # 5. Sampel 05: Noise bintik + kemiringan ringan
    text_05 = [
        "Hasil percobaan morfologi citra berhasil",
        "membersihkan bintik noise pada kertas.",
    ]
    img_05 = render_text_canvas(
        text_05,
        size=(1040, 380),
        bg_color=(240, 238, 232),
        ink_color=(35, 35, 42),
        font_size=40,
        start_pos=(65, 115),
    )
    img_05 = apply_tilt(img_05, angle_deg=-3.0)
    img_05 = cv2.GaussianBlur(img_05, (3, 3), 0)
    img_05 = apply_speckle_noise(img_05, salt_prob=0.01, pepper_prob=0.022, seed=105)

    samples = [
        ("sampel_01", img_01, "\n".join(text_01)),
        ("sampel_02", img_02, "\n".join(text_02)),
        ("sampel_03", img_03, "\n".join(text_03)),
        ("sampel_04", img_04, "\n".join(text_04)),
        ("sampel_05", img_05, "\n".join(text_05)),
    ]

    created: List[Dict[str, str]] = []
    for stem, image_bgr, ground_truth in samples:
        img_path = DATASET_DIR / f"{stem}.jpg"
        txt_path = DATASET_DIR / f"{stem}.txt"

        ok = cv2.imwrite(str(img_path), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError(f"Gagal menyimpan gambar uji: {img_path}")
        txt_path.write_text(ground_truth, encoding="utf-8")
        created.append(
            {
                "image": img_path.name,
                "txt": txt_path.name,
                "ground_truth": ground_truth,
            }
        )
        if verbose:
            print(f"Berhasil membuat {img_path.name} dan {txt_path.name}")

    if verbose:
        print(f"\nSelesai: {len(samples)} pasang sampel uji tersimpan di {DATASET_DIR}")
    return created


if __name__ == "__main__":
    generate_samples()
