"""Modul kamus kosakata Bahasa Indonesia/Inggris & post-processing ejaan OCR."""

from __future__ import annotations

import difflib
import os
import re
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = BASE_DIR / "dataset_uji"

# Kosakata inti Bahasa Indonesia (akademik, kuliah, kata hubung, kata kerja/benda umum, imbuhan)
INDONESIAN_CORE_WORDS: Tuple[str, ...] = (
    # Kata hubung, depan, ganti, penjelas umum
    "ada", "adalah", "agar", "akan", "akhir", "akibat", "aktif", "aku", "alat", "antara",
    "apabila", "apakah", "area", "atau", "atas", "awal", "bagian", "bagi", "bagaimana",
    "bahwa", "baik", "banyak", "baru", "bawah", "beberapa", "belajar", "belum", "benar",
    "bentuk", "berada", "berdasarkan", "berhasil", "berikut", "berisi", "berjalan",
    "berjumlah", "bersama", "bersih", "besar", "besok", "bila", "bisa", "boleh", "buat",
    "bukan", "bulan", "butuh", "cara", "cari", "coba", "cukup", "dalam", "dan", "dapat",
    "dari", "dasar", "data", "datang", "dengan", "depan", "detail", "detik", "di",
    "dia", "dibaca", "dibuat", "dicoba", "digunakan", "dihitung", "dilakukan",
    "diluruskan", "dimana", "dipakai", "diperoleh", "dipotong", "dirancang",
    "disimpan", "ditambah", "ditampilkan", "diterima", "diterjemahkan", "diuji",
    "diukur", "dua", "dunia", "efektif", "efisien", "ekspor", "empat", "enam",
    "faktor", "fitur", "fungsi", "gagal", "gambar", "ganda", "garis", "gelap",
    "gerakan", "goresan", "grafik", "grup", "halaman", "hanya", "hari", "harus",
    "hasil", "hingga", "hitung", "hukum", "huruf", "ialah", "ilmu", "imbuhan",
    "indonesia", "inggris", "ini", "input", "isi", "itu", "jadi", "jadwal", "jalan",
    "jam", "jarak", "jaringan", "jelas", "jenis", "jika", "juga", "jumlah", "jurnal",
    "kaca", "kalimat", "kamera", "kami", "kampus", "kapan", "karena", "kata",
    "kategori", "ke", "keadaan", "kecil", "kegiatan", "kehadiran", "kejelasan",
    "kelas", "kelompok", "keluar", "kembali", "kemiringan", "kenaikan", "kepada",
    "kertas", "kesalahan", "kestabilan", "ketajaman", "ketebalan", "ketika", "kini",
    "kiri", "kanan", "kode", "kolom", "komponen", "komputer", "komunikasi", "kondisi",
    "koneksi", "konsep", "kontras", "kontur", "konversi", "koordinat", "koreksi",
    "kosakata", "kualitas", "kunci", "kurang", "lain", "lakukan", "lalu", "lama",
    "langkah", "laporan", "latar", "latihan", "lebih", "lebar", "lelah", "lensa",
    "letak", "lima", "lingkup", "lokal", "luas", "lulus", "lurus", "macam", "maka",
    "makalah", "maksimal", "malam", "mampu", "mana", "masalah", "masih", "masing",
    "masuk", "materi", "matematika", "mau", "media", "meja", "melakukan",
    "melalui", "melihat", "memakai", "memahami", "memastikan", "membaca", "membahas",
    "membantu", "membuat", "membutuhkan", "memilih", "memiliki", "memisahkan",
    "memperbaiki", "memperbesar", "memperoleh", "mempertahankan", "memproses",
    "memulai", "menampilkan", "menambah", "mencari", "mencatat", "mencoba", "mendapat",
    "mendekati", "mendeteksi", "mendukung", "menemukan", "menentukan", "menerima",
    "menerjemahkan", "mengambil", "menganalisis", "mengatur", "mengenai", "mengenali",
    "mengerti", "menggabungkan", "menggunakan", "menghasilkan", "menghapus",
    "menghilangkan", "menghitung", "menghubungkan", "mengikuti", "mengirim",
    "mengolah", "mengubah", "mengukur", "mengurangi", "meningkat", "meningkatkan",
    "menjadi", "menjaga", "menjalankan", "menjelaskan", "menunjukkan", "menulis",
    "menurunkan", "menyambungkan", "menyatakan", "menyebabkan", "menyeluruh",
    "menyimpan", "menyusun", "merah", "merata", "meredam", "mereka", "merupakan",
    "mesin", "metode", "minggu", "minimal", "miring", "mode", "model", "modul",
    "morfologi", "mudah", "mulai", "mungkin", "naik", "nama", "namun", "nanti",
    "nilai", "normal", "normalisasi", "nyata", "objek", "oleh", "operasi",
    "optimal", "otomatis", "pada", "pagi", "pakai", "paling", "panjang", "papan",
    "paragraf", "parameter", "pasang", "pasangan", "pasti", "pecah", "pelajaran",
    "pelatihan", "pelurusan", "pembacaan", "pembagian", "pembersihan", "pembelajaran",
    "pembuatan", "pemeriksaan", "pemisahan", "pemotongan", "pemrosesan",
    "pencahayaan", "pencarian", "pendek", "penelitian", "penerjemah", "penerjemahan",
    "pengambilan", "pengaruh", "pengenalan", "pengujian", "pengukuran", "pengolahan",
    "peningkatan", "penjelasan", "penulisan", "penyusunan", "perangkat", "perbandingan",
    "perbedaan", "percobaan", "perhitungan", "perlu", "perbaikan", "permukaan",
    "persamaan", "persen", "pertama", "pesan", "peta", "piksel", "pilih", "pola",
    "posisi", "potong", "potongan", "praktik", "praktikum", "prapemrosesan",
    "presentasi", "program", "proyek", "proses", "protokol", "proyeksi", "pudar",
    "pukul", "pulpen", "pusat", "putih", "putus", "rapat", "rapi", "rata", "redup",
    "relasional", "rencana", "rentang", "resolusi", "ringkas", "ringkasan", "ruang",
    "rumus", "rusak", "saat", "saja", "salah", "sama", "sambil", "sampai", "sampel",
    "sangat", "saraf", "satu", "saya", "sebab", "sebagai", "sebelum", "sebuah",
    "secara", "sedang", "sedikit", "segera", "sehingga", "sekitar", "selain",
    "selama", "selanjutnya", "seluruh", "semakin", "sementara", "semua", "sendiri",
    "senin", "selasa", "rabu", "kamis", "jumat", "sabtu", "minggu", "sepuluh",
    "seratus", "sering", "serta", "sesuai", "setelah", "setiap", "siang", "siap",
    "sidang", "sifat", "simpan", "simulasi", "sinyal", "sisa", "sisi", "sistem",
    "skala", "skrip", "soal", "sore", "stabil", "statistik", "status", "struktur",
    "sudut", "suatu", "sudah", "sumber", "susun", "tabel", "tahap", "tahapan",
    "tahun", "tajam", "tampil", "tanda", "tanggal", "tangan", "tanpa", "tapi",
    "target", "tebal", "tegak", "teknik", "teks", "tekstur", "telah", "teman",
    "tengah", "tentang", "tentu", "teori", "tepat", "tepi", "terbaca", "terbuka",
    "terhadap", "terjadi", "terjemahan", "terlihat", "termasuk", "ternyata",
    "terpisah", "terputus", "tersedia", "tersebut", "tertentu", "terutama", "tetap",
    "tetapi", "tidak", "tiga", "tinggi", "tingkat", "tinta", "tipis", "titik",
    "toleransi", "tombol", "total", "tujuan", "tugas", "tujuh", "tulis", "tulisan",
    "turun", "ubah", "ujian", "uji", "ukuran", "ulang", "umum", "unggah", "untuk",
    "urutan", "utama", "valid", "variasi", "vektor", "versi", "visi", "waktu",
    "warna", "wajib", "wilayah", "yaitu", "yang", "zaman",
    # Istilah teknik & library terkait
    "algoritma", "aplikasi", "bimbingan", "biner", "biru", "blur", "clahe",
    "dataset", "digital", "dijkstra", "evaluasi", "fastapi", "filter", "fokus",
    "frame", "gaussian", "hvs", "kernel", "laplacian", "minarearect", "noise",
    "ocr", "opencv", "easyocr", "padding", "pena", "ponsel", "segmentasi",
    "threshold", "thresholding", "websocket", "biru", "hitam", "abu", "merah",
)

# Kosakata Bahasa Inggris (akademik, komputer, visi komputer, kata hubung & umum)
ENGLISH_CORE_WORDS: Tuple[str, ...] = (
    "about", "above", "accuracy", "across", "active", "adaptive", "after", "again",
    "against", "algebra", "algorithm", "algorithms", "align", "aligns", "all",
    "also", "among", "analysis", "and", "angle", "angles", "another", "answer",
    "any", "application", "apply", "architecture", "area", "around", "array",
    "augmentation", "auto", "automatic", "available", "average", "avoid", "axis",
    "back", "background", "ballpoint", "based", "baseline", "basic", "batch",
    "bayes", "beam", "because", "before", "being", "below", "best", "better",
    "between", "bilateral", "binary", "black", "blue", "blur", "blurred", "book",
    "border", "bottom", "bounding", "box", "boxes", "bright", "brightness",
    "browser", "button", "camera", "capture", "case", "center", "change", "channel",
    "character", "characters", "check", "clean", "cleanly", "clear", "clarifies",
    "client", "clipping", "close", "code", "color", "column", "combined", "common",
    "compare", "comparison", "complete", "component", "components", "computer",
    "connected", "connects", "contrast", "control", "convert", "coordinate",
    "core", "corner", "correct", "correction", "count", "course", "cover", "covers",
    "crop", "cropped", "curve", "dark", "data", "database", "date", "deadline",
    "deep", "default", "degree", "degrees", "deskew", "detail", "details", "detect",
    "detected", "detection", "detects", "device", "digital", "dilation", "direct",
    "distance", "distortion", "distribution", "distributions", "document",
    "documents", "dots", "down", "during", "each", "easyocr", "edge", "edges",
    "effect", "effective", "eigenvalues", "elastic", "element", "else", "enable",
    "enabled", "end", "engine", "engineering", "english", "enhance", "enhanced",
    "enhancement", "enough", "ensure", "environment", "equal", "error", "errors",
    "estimate", "estimates", "evaluate", "evaluation", "even", "every", "example",
    "export", "extraction", "faded", "fast", "fastapi", "feature", "features",
    "field", "file", "files", "filter", "filtering", "final", "find", "first",
    "focus", "font", "fonts", "for", "form", "format", "frame", "frames", "from",
    "full", "function", "further", "gaussian", "general", "generate", "good",
    "gradient", "gray", "grayscale", "great", "green", "grid", "group", "groups",
    "hand", "handwriting", "handwritten", "have", "height", "help", "helper",
    "here", "high", "higher", "horizontal", "how", "illumination", "image",
    "images", "improve", "improves", "include", "including", "index", "indonesian",
    "information", "ink", "input", "inside", "instead", "integer", "interface",
    "into", "isolated", "item", "items", "iterative", "jitter", "keep", "kernel",
    "key", "keywords", "know", "label", "language", "languages", "laplacian",
    "large", "last", "layer", "learning", "lecture", "left", "length", "less",
    "letter", "letters", "level", "library", "light", "lighting", "like", "line",
    "linear", "lines", "list", "little", "local", "london", "long", "low", "lower",
    "machine", "main", "make", "many", "margin", "mask", "matching", "matrix",
    "maximum", "mean", "measure", "median", "meeting", "merged", "message", "method",
    "methods", "metric", "metrics", "minimum", "missing", "mobile", "mode", "model",
    "models", "module", "more", "morphological", "morphology", "most", "motion",
    "much", "multi", "must", "name", "natural", "near", "need", "needs", "network",
    "neural", "new", "next", "noise", "normal", "normalization", "normalize",
    "normalized", "note", "notebook", "notes", "number", "numbers", "object",
    "objects", "offset", "only", "open", "opencv", "opening", "operating",
    "optical", "optimal", "order", "ordered", "original", "other", "otherwise",
    "out", "output", "over", "overall", "padding", "page", "pages", "paper",
    "paragraph", "parameter", "parameters", "part", "path", "pattern", "pen",
    "pencil", "percent", "performance", "phone", "photo", "pipeline", "pixel",
    "pixels", "plain", "plan", "plane", "point", "points", "polar", "position",
    "possible", "post", "power", "practice", "precision", "predict", "prepare",
    "preprocessing", "preserve", "prevents", "preview", "primary", "print",
    "printed", "probability", "problem", "process", "processing", "profile",
    "project", "projection", "properly", "python", "quality", "query", "quick",
    "random", "range", "ratio", "raw", "read", "readable", "reading", "ready",
    "real", "reason", "recognition", "recognize", "recognizes", "record", "rect",
    "red", "reduce", "reduces", "region", "regions", "related", "relative",
    "remove", "removes", "render", "rendered", "report", "request", "required",
    "resize", "resolution", "response", "result", "results", "return", "review",
    "right", "robust", "rotated", "rotation", "rough", "row", "rows", "rule",
    "ruled", "rules", "run", "running", "same", "sample", "samples", "scale",
    "scan", "scheduling", "score", "scores", "screen", "script", "search",
    "second", "section", "segment", "segmentation", "segments", "select",
    "selected", "sentence", "sentences", "separate", "sequence", "server",
    "session", "set", "several", "shadow", "shadows", "shape", "sharp",
    "sharpening", "sharpness", "sheet", "short", "should", "show", "shown",
    "shows", "side", "sides", "signal", "similar", "similarity", "simple",
    "simulates", "simulation", "single", "size", "skew", "skewed", "small",
    "smaller", "smooth", "smoothing", "soft", "software", "solid", "solution",
    "some", "sort", "sorted", "sorting", "source", "space", "spaces", "spacing",
    "special", "speckle", "speckles", "speed", "spelling", "split", "sprint",
    "stability", "stable", "stage", "stages", "standard", "start", "starts",
    "state", "static", "status", "step", "steps", "still", "stop", "stored",
    "straight", "stream", "strip", "stroke", "strokes", "structure", "study",
    "subject", "submit", "such", "summary", "support", "surface", "switch",
    "synthetic", "system", "systems", "table", "take", "target", "task", "tasks",
    "teacher", "team", "technique", "technology", "temporary", "term", "terms",
    "test", "testing", "text", "texts", "texture", "than", "that", "the", "their",
    "them", "then", "theory", "there", "these", "they", "thick", "thin", "think",
    "third", "this", "those", "though", "threads", "three", "threshold",
    "thresholding", "through", "tilt", "tilted", "time", "today", "together",
    "token", "tokens", "tolerance", "tools", "top", "total", "toward", "track",
    "training", "transform", "transforms", "translate", "translation", "transpose",
    "tree", "true", "two", "type", "types", "under", "uneven", "unit", "units",
    "until", "update", "upload", "upper", "upscale", "usage", "use", "used",
    "useful", "user", "using", "usually", "valid", "validation", "value", "values",
    "variable", "variance", "variation", "various", "vector", "verify", "version",
    "vertical", "very", "video", "view", "vision", "visual", "visualization",
    "vocabulary", "wait", "want", "water", "wave", "ways", "webcam", "weekly",
    "weight", "well", "were", "what", "when", "where", "which", "while", "white",
    "whole", "whose", "wide", "width", "will", "window", "windows", "with",
    "within", "without", "word", "words", "work", "working", "works", "world",
    "write", "writing", "written", "wrong", "year", "years", "yellow", "your",
)


class CorrectionDictionary:
    """Mengelola kosakata ID/EN serta koreksi digit nyasar dan ejaan berbasis difflib."""

    def __init__(self, dataset_dir: Path = DEFAULT_DATASET_DIR) -> None:
        self.dataset_dir = dataset_dir
        self._lock = threading.Lock()
        self._vocab_set: Set[str] = set()
        self._vocab_by_len: Dict[int, List[str]] = {}
        self._known_txt_signature: Tuple[int, float] = (-1, 0.0)
        self._last_check_monotonic: float = 0.0
        self.refresh_vocabulary(force=True)

    def _collect_txt_entries(self) -> Tuple[List[Path], Tuple[int, float]]:
        """Memindai metadata file .txt di dataset_uji/ dengan satu kali os.scandir."""
        if not self.dataset_dir.exists():
            return [], (0, 0.0)

        txt_paths: List[Path] = []
        latest_mtime = 0.0
        with os.scandir(self.dataset_dir) as entries:
            for entry in entries:
                if entry.is_file() and entry.name.lower().endswith(".txt"):
                    txt_paths.append(Path(entry.path))
                    try:
                        mt = entry.stat().st_mtime
                        if mt > latest_mtime:
                            latest_mtime = mt
                    except OSError:
                        pass

        txt_paths.sort(key=lambda p: p.name.lower())
        return txt_paths, (len(txt_paths), latest_mtime)

    def _scan_dataset_txt_words(self) -> Tuple[Set[str], Tuple[int, float]]:
        """Mempelajari kata alfabet valid dari seluruh file .txt di folder dataset_uji/."""
        learned: Set[str] = set()
        txt_files, sig = self._collect_txt_entries()

        for txt_path in txt_files:
            try:
                content = txt_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for token in re.findall(r"[A-Za-z]+", content):
                if len(token) >= 2:
                    learned.add(token.lower())

        return learned, sig

    def refresh_vocabulary(self, force: bool = False) -> None:
        """Memuat ulang kamus inti plus kata-kata yang dipelajari dari dataset_uji/*.txt."""
        now = time.monotonic()
        with self._lock:
            if not force and self._vocab_set and (now - self._last_check_monotonic) < 10.0:
                return
            self._last_check_monotonic = now

            if not force and self.dataset_dir.exists():
                _, curr_sig = self._collect_txt_entries()
                if curr_sig == self._known_txt_signature and self._vocab_set:
                    return

            learned, sig = self._scan_dataset_txt_words()
            combined: Set[str] = set(INDONESIAN_CORE_WORDS) | set(ENGLISH_CORE_WORDS) | learned

            by_len: Dict[int, List[str]] = {}
            for w in sorted(combined):
                by_len.setdefault(len(w), []).append(w)

            self._vocab_set = combined
            self._vocab_by_len = by_len
            self._known_txt_signature = sig

    def fix_confused_digits_in_token(self, token: str) -> str:
        """Mengubah angka nyasar (0->o, 1/|->i/l, 5->s, 8->b) yang diapit huruf alfabet."""
        if not token:
            return ""
        alpha_count = sum(1 for ch in token if ch.isalpha())
        if alpha_count < 2:
            return token

        chars = list(token)
        vowels = set("aeiouAEIOU")
        n = len(chars)
        simple_map = {"0": "o", "5": "s", "8": "b"}

        for i, ch in enumerate(chars):
            if ch not in {"0", "1", "|", "5", "8"}:
                continue
            left = chars[i - 1] if i > 0 else ""
            right = chars[i + 1] if i + 1 < n else ""
            if not (left.isalpha() and right.isalpha()):
                continue

            prefer_upper = left.isupper() and right.isupper()
            if ch in simple_map:
                repl = simple_map[ch]
                chars[i] = repl.upper() if prefer_upper else repl
            else:
                # Untuk '1' atau '|', uji substitusi 'i' vs 'l' terhadap kamus terlebih dahulu
                cand_i = "".join(chars[:i] + ["i"] + chars[i + 1 :]).lower()
                cand_l = "".join(chars[:i] + ["l"] + chars[i + 1 :]).lower()
                in_i = cand_i in self._vocab_set
                in_l = cand_l in self._vocab_set
                if in_i and not in_l:
                    repl = "i"
                elif in_l and not in_i:
                    repl = "l"
                else:
                    repl = "l" if left in vowels else "i"
                chars[i] = repl.upper() if prefer_upper else repl

        return "".join(chars)

    @staticmethod
    def _apply_case_template(source: str, corrected_lower: str) -> str:
        """Mempertahankan gaya huruf kapital awal atau seluruh kapital dari kata asal."""
        if source.isupper():
            return corrected_lower.upper()
        if source[:1].isupper() and source[1:].islower():
            return corrected_lower.capitalize()
        return corrected_lower

    def correct_word(self, word: str, cutoff: float = 0.78) -> str:
        """Mengoreksi satu kata berbasis difflib.get_close_matches(..., cutoff=0.78)."""
        if not word:
            return ""

        digit_fixed = self.fix_confused_digits_in_token(word)
        if not digit_fixed.isalpha() or len(digit_fixed) < 4:
            return digit_fixed

        lower = digit_fixed.lower()
        if lower in self._vocab_set:
            return digit_fixed

        # Jangan mengubah singkatan huruf kapital penuh yang mungkin bukan kata kamus
        if digit_fixed.isupper() and len(digit_fixed) <= 5:
            return digit_fixed

        # Kumpulkan kandidat panjang berdekatan [len-1 .. len+2] agar pencarian cepat & presisi
        cand_pool: List[str] = []
        wlen = len(lower)
        for length in range(max(3, wlen - 1), wlen + 3):
            cand_pool.extend(self._vocab_by_len.get(length, ()))

        if not cand_pool:
            return digit_fixed

        matches = difflib.get_close_matches(lower, cand_pool, n=1, cutoff=cutoff)
        if not matches:
            return digit_fixed

        return self._apply_case_template(digit_fixed, matches[0])

    def postprocess_text(self, text: str, cutoff: float = 0.78) -> str:
        """Membersihkan teks OCR: rapikan spasi, benahi angka nyasar, dan koreksi ejaan kamus."""
        if not text:
            return ""
        self.refresh_vocabulary(force=False)

        def _replace_token(match: re.Match[str]) -> str:
            raw_tok = match.group(0)
            return self.correct_word(raw_tok, cutoff=cutoff)

        cleaned_lines: List[str] = []
        for raw_line in text.splitlines():
            fixed_line = re.sub(r"[A-Za-z0-9\|]+", _replace_token, raw_line)
            fixed_line = re.sub(r"[ \t]{2,}", " ", fixed_line).strip()
            if fixed_line:
                cleaned_lines.append(fixed_line)
        return "\n".join(cleaned_lines)


_dict_singleton: CorrectionDictionary | None = None
_dict_lock = threading.Lock()


def get_correction_dictionary() -> CorrectionDictionary:
    """Mengembalikan instance singleton CorrectionDictionary."""
    global _dict_singleton
    if _dict_singleton is None:
        with _dict_lock:
            if _dict_singleton is None:
                _dict_singleton = CorrectionDictionary()
    return _dict_singleton

