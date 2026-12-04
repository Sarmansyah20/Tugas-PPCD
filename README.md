# Sistem Penerjemah Tulisan Tangan Tidak Rapi ke Teks Digital
# Berbasis Citra Statis dan Kamera Real-Time Menggunakan OpenCV + EasyOCR (Mode Terminal)

Aplikasi Python desktop/terminal menggunakan **OpenCV (`cv2`)**, **EasyOCR** (`id` & `en`), **Pillow**, dan **NumPy**.

## Struktur Proyek

```text
tugas_akhir_penerjemah_tulisan/
├── main.py                # Aplikasi utama mode terminal (menu interaktif + CLI + cv2.imshow)
├── processor.py           # Pipeline OpenCV (LAB-CLAHE, shadow/line removal, CC filter, deskew) & EasyOCR
├── kamus_koreksi.py       # Kamus ID/EN & koreksi digit/ejaan OCR berbasis difflib
├── evaluate.py            # Evaluasi batch OpenCV OFF vs ON + ekspor laporan CSV
├── generate_dataset.py    # Generator 300 sampel sintetis + pengunduh Teklia/IAM-line & sampel publik
├── buat_sampel_awal.py    # Generator 5 sampel uji awal
├── dataset_uji/           # Kumpulan citra uji (.jpg) beserta kunci jawaban (.txt)
├── hasil_evaluasi.csv     # Laporan hasil evaluasi akurasi & CER
└── requirements.txt       # Daftar dependensi Python
```

## Cara Menjalankan dari Terminal

1. Install dependensi (jika menggunakan environment baru):
   ```powershell
   pip install -r requirements.txt
   ```
2. Jalankan program utama:
   ```powershell
   python main.py
   ```
   Akan muncul menu interaktif terminal:
   - `[1]` **Kamera Real-Time**: Membuka jendela kamera OpenCV (`cv2.VideoCapture`) lengkap dengan kotak ROI, sensor fokus Laplacian + stabilitas EMA, dan auto-capture burst 3 frame terbaik.
   - `[2]` **Terjemahkan Gambar Statis**: Membaca file gambar atau sampel dari `dataset_uji/`, membandingkan OpenCV OFF vs ON, dan menampilkan kolase 5 tahapan OpenCV.
   - `[3]` **Evaluasi Dataset**: Menguji akurasi (`SequenceMatcher`) dan CER pada sampel `dataset_uji/` lalu menyimpannya ke `hasil_evaluasi.csv`.
   - `[4]` **Kelola / Tambah Dataset**: Melihat ringkasan dataset atau menambahkan sampel sintetis / `Teklia/IAM-line`.

### Contoh Perintah Langsung (CLI)

- Buka kamera real-time langsung:
  ```powershell
  python main.py --camera
  ```
- Terjemahkan satu gambar dan bandingkan mode OFF vs ON:
  ```powershell
  python main.py --image dataset_uji/sampel_001.jpg --compare
  ```
- Uji gambar tanpa membuka jendela GUI (output teks terminal saja):
  ```powershell
  python main.py --image dataset_uji/sampel_001.jpg --no-gui
  ```
- Evaluasi cepat 20 sampel dari `dataset_uji/`:
  ```powershell
  python main.py --eval --limit 20
  ```
- Cek statistik isi folder `dataset_uji/`:
  ```powershell
  python main.py --dataset-info
  ```
