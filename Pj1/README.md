cd ~/Computer-Vision-and-Deep-learning-PJ1
cat <<'EOF' > Pj1/README.md
# Pj1: Perception System Concept and Design (+ Pertemuan 9: MLflow & MLOps)

Natasyahratu Zulharni | 4222401005 | RET503 Computer Vision and Deep Learning

Sistem persepsi untuk Security Patrol Robot yang mendeteksi **mobil (car)** dan **motor (motorcycle)** dengan YOLO26n, mulai dari rancangan dataset, pelatihan eksperimen, hingga pencatatan MLOps menggunakan **MLflow** dan pemilihan model **champion** untuk dibawa ke Pertemuan 10 (konversi ONNX/TensorRT).

## 1. Lingkup persepsi

Robot patroli perlu membedakan mobil dan motor di lingkungan sekitar saat berpatroli. Keluaran yang dibutuhkan sistem: kelas objek (`car` atau `motorcycle`) dan kotak pembatas di dalam gambar kamera.

## 2. Dataset

- Sumber: 114 foto mobil dan motor dari internet (disiapkan oleh anggota kelompok). 103 foto dipakai karena memiliki kotak objek, 11 foto dilewati karena tidak berisi objek yang terdeteksi.
- Anotasi: label awal dibuat **otomatis** dengan model YOLO pretrained COCO, lalu diperiksa dengan `01_cek_anotasi.py` (0 masalah ditemukan).
- Jumlah kotak: `car` 53, `motorcycle` 81.
- Pembagian (`05_split_dataset_yolo.py`, seed 42): train 72, val 20, test 11 gambar.
- Sidik jari label: `B423D13CAF1C`.

## 3. Eksperimen, Benchmark FPS, dan MLflow Tracking (Pertemuan 9)

Seluruh eksperimen dilatih dan diukur kecepatannya pada perangkat lokal yang sama (CPU, `batch=1`, 10 kali pemanasan), lalu dicatat ke MLflow (`mlflow.db`, experiment `pj1-4222401005`) menggunakan `08_catat_mlflow.py`.

| Eksperimen | Perubahan Utama | mAP50 | mAP50-95 (val) | Precision | Recall | FPS (CPU) | Latency (ms) | p95 (ms) | % FPS Tercepat | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **E1_pretrained** | Baseline (`yolo26n.pt`, `imgsz=416`, 30 ep) | 0,998 | **0,821** | 0,927 | 1,000 | **29,87** | 33,48 | 60,04 | **98,9%** | **Champion** (`stage=champion`) |
| E2_scratch | Tanpa pretrained (`yolo26n.yaml`, `imgsz=416`) | 0,236 | 0,065 | 0,325 | 0,383 | 30,20 | 33,12 | 48,87 | 100,0% | Ditolak (underfitting) |
| E3_tuning | `imgsz=640`, 30 ep | 1,000 | 0,917 | 0,988 | 1,000 | 21,98 | 45,50 | 66,42 | 72,8% | Ditolak (< 80% FPS) |
| E4_epochs50 | `imgsz=640`, `epochs=50` | 1,000 | 0,935 | 0,991 | 1,000 | 22,24 | 44,97 | 56,70 | 73,6% | Ditolak (< 80% FPS) |
| E4_mosaic0 | `imgsz=640`, 30 ep, `mosaic=0` | 0,994 | 0,848 | 0,985 | 0,933 | 20,38 | 49,06 | 61,84 | 67,5% | Ditolak (< 80% FPS) |

## 4. Pemilihan Model Champion & Analisis

- **Aturan pemilihan champion:** `val_mAP50_95` tertinggi di antara run yang memenuhi batas kecepatan minimal **80% dari run tercepat**.
- Run tercepat adalah `E2_scratch` (**30,20 FPS**), sehingga ambang batas 80% berada pada **24,16 FPS**.
- **Champion terpilih: `E1_pretrained`** (`yolo26n.pt`, `imgsz=416`, 30 epoch) dengan **29,87 FPS** (98,9% dari tercepat; latensi 33,48 ms; p95 60,04 ms) dan **`val_mAP50_95` 0,821** (`val_mAP50` 0,998).
- **Perbandingan dengan kandidat lain:**
  - `E4_epochs50` (0,935; 22,24 FPS), `E3_tuning` (0,917; 21,98 FPS), dan `E4_mosaic0` (0,848; 20,38 FPS) menghasilkan akurasi lebih tinggi berkat `imgsz=640`, namun ketiganya berada di bawah batas 80% kecepatan (67,5%–73,6%).
  - Mematikan augmentasi mosaic (`E4_mosaic0`) menurunkan `val_mAP50_95` dari 0,917 (`E3_tuning`) menjadi 0,848, menunjukkan augmentasi mosaic membantu pada dataset kecil.
  - `E2_scratch` mengalami underfitting parah (`val_mAP50_95` 0,065) karena dilatih tanpa bobot pretrained pada 72 gambar latih.

## 5. Isi folder

| Isi | Lokasi |
|---|---|
| Skrip pencatat MLflow | `08_catat_mlflow.py` |
| Database & artefak MLflow | `mlflow.db` dan `mlruns/` |
| Dataset berlabel YOLO | `dataset_yolo/` |
| Dataset siap latih (train/val/test dan `data.yaml`) | `dataset_pj1/` |
| Tabel ringkasan hasil | `hasil_praktik_4222401005.txt` dan `.csv` |
| Hasil eksperimen (E1–E4 + `weights/best.pt`) | `hasil_praktik/` |

## 6. Cara melihat dashboard MLflow & menjalankan ulang

```bash
cd Pj1
source ~/venv-pj1/bin/activate

# Catat ulang eksperimen + ukur FPS
python 08_catat_mlflow.py --nim 4222401005 --ukur-fps --dataset dataset_pj1/images/val

# Jalankan dashboard MLflow (buka http://127.0.0.1:5000, mode Model training)
mlflow ui --backend-store-uri sqlite:///mlflow.db
