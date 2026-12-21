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

| Eksperimen | Perubahan Utama | mAP50 | mAP50-95 (val) | Precision | Recall | FPS (CPU) | Latency (ms) | p95 (ms) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| E1_pretrained | Baseline (`yolo26n.pt`, `imgsz=416`, 30 ep) | 0,998 | 0,821 | 0,927 | 1,000 | 29,87 | 33,48 | 60,04 | Baseline cepat |
| E2_scratch | Tanpa pretrained (`yolo26n.yaml`, `imgsz=416`) | 0,236 | 0,065 | 0,325 | 0,383 | 30,20 | 33,12 | 48,87 | Ditolak (underfitting) |
| E3_tuning | `imgsz=640`, 30 ep | 1,000 | 0,917 | 0,988 | 1,000 | 21,98 | 45,50 | 66,42 | Champion awal (E1–E3) |
| **E4_epochs50** | **`imgsz=640`, `epochs=50`** | **1,000** | **0,935** | **0,991** | **1,000** | **22,24** | **44,97** | **56,70** | **Champion** (`stage=champion`) |
| E4_mosaic0 | `imgsz=640`, 30 ep, `mosaic=0` | 0,994 | 0,848 | 0,985 | 0,933 | 20,38 | 49,06 | 61,84 | Lebih rendah dari E3 & E4_epochs50 |

## 4. Pemilihan Model Champion & Analisis

- **Tahap E1–E3:** berdasarkan nilai `val_mAP50_95` tertinggi, **`E3_tuning`** (`0,917`) terpilih sebagai champion awal, mengungguli `E1_pretrained` (`0,821`) dan `E2_scratch` (`0,065`).
- **Tahap E4 (eksperimen tambahan):** dua variasi dibuat dari `E3_tuning` dengan satu perubahan parameter, yaitu `E4_epochs50` (`epochs=50`) dan `E4_mosaic0` (`mosaic=0`).
- **Champion final: `E4_epochs50`** (`yolo26n.pt`, `imgsz=640`, 50 epoch) menggantikan `E3_tuning` karena mencapai **`val_mAP50_95` tertinggi sebesar 0,935** (`val_mAP50` 1,000, precision 0,991, recall 1,000) dengan kecepatan **22,24 FPS** (latensi rata-rata 44,97 ms dan p95 56,70 ms—lebih cepat sekaligus lebih stabil dibanding `E3_tuning` yang 21,98 FPS / p95 66,42 ms).
- **Perbandingan dengan kandidat lain:**
  - `E1_pretrained` lebih cepat (**29,87 FPS** / 33,48 ms) berkat `imgsz=416`, namun `val_mAP50_95`-nya terpaut cukup jauh di `0,821` (selisih `-0,114` dibanding `E4_epochs50`).
  - Mematikan augmentasi mosaic (`E4_mosaic0`) menurunkan `val_mAP50_95` dari `0,917` (`E3_tuning`) menjadi `0,848` dengan kecepatan lebih lambat (`20,38 FPS`), menunjukkan augmentasi mosaic membantu pada dataset kecil.
  - `E2_scratch` mengalami underfitting parah (`val_mAP50_95` `0,065`) karena dilatih dari bobot acak tanpa pretrained pada 72 gambar latih.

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
```
