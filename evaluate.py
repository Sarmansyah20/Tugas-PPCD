"""Skrip evaluasi otomatis untuk membandingkan performa OCR OpenCV OFF vs ON."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from processor import get_processor


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_uji"
OUTPUT_CSV = BASE_DIR / "hasil_evaluasi.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass
class EvaluationRow:
    """Menyimpan hasil evaluasi perbandingan satu gambar uji."""

    filename: str
    ground_truth: str
    text_off: str
    confidence_off: float
    similarity_off: float
    cer_off: float
    time_off_ms: float
    text_on: str
    confidence_on: float
    similarity_on: float
    cer_on: float
    time_on_ms: float

    @property
    def confidence_delta(self) -> float:
        return round(self.confidence_on - self.confidence_off, 2)

    @property
    def similarity_delta(self) -> float:
        return round(self.similarity_on - self.similarity_off, 2)

    @property
    def cer_reduction(self) -> float:
        return round(self.cer_off - self.cer_on, 2)


def normalize_text(text: str) -> str:
    """Menormalisasi spasi dan baris baru untuk perbandingan teks yang adil."""
    return " ".join((text or "").split())


def compute_text_metrics(reference: str, hypothesis: str) -> Tuple[float, float]:
    """Menghitung kemiripan teks (%) dan Character Error Rate / CER (%) via SequenceMatcher."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)

    if not ref and not hyp:
        return 100.0, 0.0
    if not ref:
        return 0.0, 100.0

    matcher = SequenceMatcher(None, ref, hyp)
    similarity_pct = round(matcher.ratio() * 100.0, 2)

    edits = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            edits += max(i2 - i1, j2 - j1)
        elif tag == "delete":
            edits += i2 - i1
        elif tag == "insert":
            edits += j2 - j1

    cer_pct = round((edits / float(len(ref))) * 100.0, 2)
    return similarity_pct, cer_pct


def collect_dataset_pairs(
    dataset_dir: Path, warn_unpaired: bool = True
) -> List[Tuple[Path, Path]]:
    """Mengumpulkan seluruh pasangan gambar uji dan file kunci jawaban .txt."""
    if not dataset_dir.exists():
        return []

    pairs: List[Tuple[Path, Path]] = []
    image_files = sorted(
        (
            p
            for p in dataset_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name.lower(),
    )

    for img_path in image_files:
        txt_path = img_path.with_suffix(".txt")
        if not txt_path.exists():
            if warn_unpaired:
                print(
                    f"[PERINGATAN] Pasangan kunci jawaban tidak ditemukan untuk {img_path.name}, dilewati."
                )
            continue
        pairs.append((img_path, txt_path))

    return pairs


def collect_unpaired_images(dataset_dir: Path) -> List[str]:
    """Mengembalikan daftar nama gambar yang belum memiliki file .txt pasangan."""
    if not dataset_dir.exists():
        return []
    return [
        p.name
        for p in sorted(dataset_dir.iterdir(), key=lambda x: x.name.lower())
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and not p.with_suffix(".txt").exists()
    ]


def build_summary_dict(
    rows: List[EvaluationRow], skipped_unpaired: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Menghitung statistik ringkasan rata-rata evaluasi dataset."""
    if not rows:
        return {
            "total_evaluated": 0,
            "avg_confidence_off": 0.0,
            "avg_confidence_on": 0.0,
            "avg_confidence_delta": 0.0,
            "avg_accuracy_off": 0.0,
            "avg_accuracy_on": 0.0,
            "avg_accuracy_delta": 0.0,
            "avg_cer_off": 0.0,
            "avg_cer_on": 0.0,
            "avg_cer_reduction": 0.0,
            "avg_time_off_ms": 0.0,
            "avg_time_on_ms": 0.0,
            "skipped_unpaired": skipped_unpaired or [],
        }

    count = float(len(rows))
    avg_conf_off = sum(r.confidence_off for r in rows) / count
    avg_conf_on = sum(r.confidence_on for r in rows) / count
    avg_sim_off = sum(r.similarity_off for r in rows) / count
    avg_sim_on = sum(r.similarity_on for r in rows) / count
    avg_cer_off = sum(r.cer_off for r in rows) / count
    avg_cer_on = sum(r.cer_on for r in rows) / count
    avg_time_off = sum(r.time_off_ms for r in rows) / count
    avg_time_on = sum(r.time_on_ms for r in rows) / count

    return {
        "total_evaluated": len(rows),
        "avg_confidence_off": round(avg_conf_off, 2),
        "avg_confidence_on": round(avg_conf_on, 2),
        "avg_confidence_delta": round(avg_conf_on - avg_conf_off, 2),
        "avg_accuracy_off": round(avg_sim_off, 2),
        "avg_accuracy_on": round(avg_sim_on, 2),
        "avg_accuracy_delta": round(avg_sim_on - avg_sim_off, 2),
        "avg_cer_off": round(avg_cer_off, 2),
        "avg_cer_on": round(avg_cer_on, 2),
        "avg_cer_reduction": round(avg_cer_off - avg_cer_on, 2),
        "avg_time_off_ms": round(avg_time_off, 1),
        "avg_time_on_ms": round(avg_time_on, 1),
        "skipped_unpaired": skipped_unpaired or [],
    }


def evaluate_dataset(
    dataset_dir: Path = DATASET_DIR,
    csv_path: Path = OUTPUT_CSV,
    verbose: bool = False,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Menjalankan evaluasi batch OFF vs ON pada dataset_uji dan menyimpan CSV."""
    pairs = collect_dataset_pairs(dataset_dir, warn_unpaired=verbose)
    unpaired = collect_unpaired_images(dataset_dir)
    if not pairs:
        return {
            "rows": [],
            "row_objects": [],
            "summary": build_summary_dict([], skipped_unpaired=unpaired),
            "csv_path": str(csv_path),
        }

    if max_samples is not None and 0 < max_samples < len(pairs):
        # Sampling merata lintas kategori/prefix agar sampel tetap representatif
        indices = [
            min(len(pairs) - 1, int(i * len(pairs) / max_samples))
            for i in range(max_samples)
        ]
        pairs = [pairs[idx] for idx in indices]

    processor = get_processor()
    results: List[EvaluationRow] = []
    total = len(pairs)

    for idx, (img_path, txt_path) in enumerate(pairs, start=1):
        if progress_callback is not None:
            progress_callback(idx, total, img_path.name)
        image_bytes = img_path.read_bytes()
        ground_truth = txt_path.read_text(encoding="utf-8").strip()

        if verbose:
            print(f"[{idx}/{total}] Memproses {img_path.name}...")

        # 1. Pengujian pertama: Preprocessing OpenCV OFF
        res_off = processor.process_image(
            image_bytes=image_bytes, use_preprocessing=False, roi=None, encode_stages=False
        )
        sim_off, cer_off = compute_text_metrics(ground_truth, res_off["text"])

        # 2. Pengujian kedua: Preprocessing OpenCV ON
        res_on = processor.process_image(
            image_bytes=image_bytes, use_preprocessing=True, roi=None, encode_stages=False
        )
        sim_on, cer_on = compute_text_metrics(ground_truth, res_on["text"])

        row = EvaluationRow(
            filename=img_path.name,
            ground_truth=ground_truth,
            text_off=str(res_off["text"]),
            confidence_off=float(res_off["average_confidence"]),
            similarity_off=sim_off,
            cer_off=cer_off,
            time_off_ms=float(res_off["processing_time_ms"]),
            text_on=str(res_on["text"]),
            confidence_on=float(res_on["average_confidence"]),
            similarity_on=sim_on,
            cer_on=cer_on,
            time_on_ms=float(res_on["processing_time_ms"]),
        )
        results.append(row)

        if verbose:
            print(
                f"    OFF -> Conf: {row.confidence_off:5.1f}% | Kemiripan: {row.similarity_off:5.1f}% | CER: {row.cer_off:5.1f}%"
            )
            print(
                f"    ON  -> Conf: {row.confidence_on:5.1f}% | Kemiripan: {row.similarity_on:5.1f}% | CER: {row.cer_on:5.1f}%"
            )

    save_results_csv(results, csv_path)
    summary = build_summary_dict(results, skipped_unpaired=unpaired)

    serialized_rows = [
        {
            "filename": r.filename,
            "ground_truth": normalize_text(r.ground_truth),
            "text_off": normalize_text(r.text_off),
            "confidence_off": r.confidence_off,
            "accuracy_off": r.similarity_off,
            "cer_off": r.cer_off,
            "time_off_ms": r.time_off_ms,
            "text_on": normalize_text(r.text_on),
            "confidence_on": r.confidence_on,
            "accuracy_on": r.similarity_on,
            "cer_on": r.cer_on,
            "time_on_ms": r.time_on_ms,
            "confidence_delta": r.confidence_delta,
            "accuracy_delta": r.similarity_delta,
            "cer_reduction": r.cer_reduction,
        }
        for r in results
    ]

    return {
        "rows": serialized_rows,
        "row_objects": results,
        "summary": summary,
        "csv_path": str(csv_path),
    }


def save_results_csv(rows: List[EvaluationRow], csv_path: Path) -> None:
    """Menyimpan hasil evaluasi ke file CSV rapi untuk Microsoft Excel."""
    fieldnames = [
        "nama_file",
        "teks_kunci",
        "teks_off",
        "confidence_off_persen",
        "kemiripan_off_persen",
        "cer_off_persen",
        "waktu_off_ms",
        "teks_on",
        "confidence_on_persen",
        "kemiripan_on_persen",
        "cer_on_persen",
        "waktu_on_ms",
        "selisih_confidence_persen",
        "selisih_kemiripan_persen",
        "penurunan_cer_persen",
    ]

    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    "nama_file": row.filename,
                    "teks_kunci": normalize_text(row.ground_truth),
                    "teks_off": normalize_text(row.text_off),
                    "confidence_off_persen": f"{row.confidence_off:.2f}",
                    "kemiripan_off_persen": f"{row.similarity_off:.2f}",
                    "cer_off_persen": f"{row.cer_off:.2f}",
                    "waktu_off_ms": f"{row.time_off_ms:.1f}",
                    "teks_on": normalize_text(row.text_on),
                    "confidence_on_persen": f"{row.confidence_on:.2f}",
                    "kemiripan_on_persen": f"{row.similarity_on:.2f}",
                    "cer_on_persen": f"{row.cer_on:.2f}",
                    "waktu_on_ms": f"{row.time_on_ms:.1f}",
                    "selisih_confidence_persen": f"{row.confidence_delta:+.2f}",
                    "selisih_kemiripan_persen": f"{row.similarity_delta:+.2f}",
                    "penurunan_cer_persen": f"{row.cer_reduction:+.2f}",
                }
            )

        if rows:
            count = float(len(rows))
            avg_conf_off = sum(r.confidence_off for r in rows) / count
            avg_conf_on = sum(r.confidence_on for r in rows) / count
            avg_sim_off = sum(r.similarity_off for r in rows) / count
            avg_sim_on = sum(r.similarity_on for r in rows) / count
            avg_cer_off = sum(r.cer_off for r in rows) / count
            avg_cer_on = sum(r.cer_on for r in rows) / count
            avg_time_off = sum(r.time_off_ms for r in rows) / count
            avg_time_on = sum(r.time_on_ms for r in rows) / count

            writer.writerow(
                {
                    "nama_file": "RATA-RATA",
                    "teks_kunci": "-",
                    "teks_off": "-",
                    "confidence_off_persen": f"{avg_conf_off:.2f}",
                    "kemiripan_off_persen": f"{avg_sim_off:.2f}",
                    "cer_off_persen": f"{avg_cer_off:.2f}",
                    "waktu_off_ms": f"{avg_time_off:.1f}",
                    "teks_on": "-",
                    "confidence_on_persen": f"{avg_conf_on:.2f}",
                    "kemiripan_on_persen": f"{avg_sim_on:.2f}",
                    "cer_on_persen": f"{avg_cer_on:.2f}",
                    "waktu_on_ms": f"{avg_time_on:.1f}",
                    "selisih_confidence_persen": f"{avg_conf_on - avg_conf_off:+.2f}",
                    "selisih_kemiripan_persen": f"{avg_sim_on - avg_sim_off:+.2f}",
                    "penurunan_cer_persen": f"{avg_cer_off - avg_cer_on:+.2f}",
                }
            )


def print_summary(rows: List[EvaluationRow]) -> None:
    """Mencetak ringkasan hasil evaluasi dan rata-rata peningkatan akurasi."""
    count = float(len(rows))
    avg_conf_off = sum(r.confidence_off for r in rows) / count
    avg_conf_on = sum(r.confidence_on for r in rows) / count
    avg_sim_off = sum(r.similarity_off for r in rows) / count
    avg_sim_on = sum(r.similarity_on for r in rows) / count
    avg_cer_off = sum(r.cer_off for r in rows) / count
    avg_cer_on = sum(r.cer_on for r in rows) / count
    avg_time_off = sum(r.time_off_ms for r in rows) / count
    avg_time_on = sum(r.time_on_ms for r in rows) / count

    print("\n" + "=" * 78)
    print("RINGKASAN EVALUASI OTOMATIS (OPENCV OFF vs OPENCV ON)")
    print("=" * 78)
    print(f"Jumlah citra uji                 : {len(rows)} gambar")
    print(
        f"Rata-rata Confidence Score       : OFF {avg_conf_off:6.2f}%  ->  ON {avg_conf_on:6.2f}%  "
        f"(Selisih: {avg_conf_on - avg_conf_off:+.2f}%)"
    )
    print(
        f"Rata-rata Kemiripan Teks (Ratio) : OFF {avg_sim_off:6.2f}%  ->  ON {avg_sim_on:6.2f}%  "
        f"(Peningkatan: {avg_sim_on - avg_sim_off:+.2f}%)"
    )
    print(
        f"Rata-rata Character Error (CER)  : OFF {avg_cer_off:6.2f}%  ->  ON {avg_cer_on:6.2f}%  "
        f"(Penurunan Error: {avg_cer_off - avg_cer_on:+.2f}%)"
    )
    print(
        f"Rata-rata Waktu Pemrosesan       : OFF {avg_time_off:6.1f} ms ->  ON {avg_time_on:6.1f} ms"
    )
    print("=" * 78)
    print(f"Hasil lengkap disimpan ke: {OUTPUT_CSV}")


def main() -> None:
    """Menjalankan evaluasi pasangan citra dan kunci jawaban di dataset_uji/."""
    parser = argparse.ArgumentParser(
        description="Evaluasi akurasi OCR OpenCV OFF vs ON pada dataset_uji/."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Batasi jumlah sampel uji (sampling merata) agar evaluasi cepat.",
    )
    args = parser.parse_args()

    pairs = collect_dataset_pairs(DATASET_DIR)
    if not pairs:
        print(
            f"Tidak ditemukan pasangan gambar & file .txt di '{DATASET_DIR}'.\n"
            "Jalankan 'python buat_sampel_awal.py' terlebih dahulu atau tambahkan gambar uji."
        )
        return

    target_n = len(pairs) if args.limit is None else min(len(pairs), max(1, args.limit))
    print(f"Memuat model EasyOCR dan mengevaluasi {target_n} dari {len(pairs)} data uji...\n")
    result = evaluate_dataset(
        DATASET_DIR, OUTPUT_CSV, verbose=True, max_samples=args.limit
    )
    print_summary(result["row_objects"])


if __name__ == "__main__":
    main()

