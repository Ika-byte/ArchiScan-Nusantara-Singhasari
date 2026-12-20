<h3 align="center">Identifikasi Arsitektur Candi dan Situs Bersejarah Nusantara<br>Heritage Landmark and Era Classification</h3>

<p align="center">
  Klasifikasi candi peninggalan Kerajaan Singhasari berbasis deep learning<br>
  <b>ResNet50</b> &nbsp;·&nbsp; <b>InceptionV3</b> &nbsp;·&nbsp; <b>Grad-CAM</b>
</p>

<p align="center">
  <a href="https://archiscan-nusantara.streamlit.app/"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Streamlit App"></a>
  <a href="https://colab.research.google.com/drive/17gmdLa95yWB8nJEvIgciuUigSNJcPpuR?usp=sharing"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Test%20Accuracy-100%25-brightgreen" alt="Test Accuracy">
  <img src="https://img.shields.io/badge/Classes-3-informational" alt="Classes">
  <img src="https://img.shields.io/badge/Dataset-Roboflow-6706CE" alt="Dataset">
</p>

<br>

| Tautan | URL |
|---|---|
| Live Demo (Streamlit) | [https://archiscan-nusantara.streamlit.app/](https://archiscan-nusantara.streamlit.app/) |
| Notebook (Google Colab) | [https://colab.research.google.com/drive/17gmdLa95yWB8nJEvIgciuUigSNJcPpuR](https://colab.research.google.com/drive/17gmdLa95yWB8nJEvIgciuUigSNJcPpuR?usp=sharing) |
| Repository | [https://github.com/Ika-byte/ArchiScan-Nusantara-Singhasari](https://github.com/Ika-byte/ArchiScan-Nusantara-Singhasari) |
| Dokumentasi (README) | [https://github.com/Ika-byte/ArchiScan-Nusantara-Singhasari/blob/main/README.md](https://github.com/Ika-byte/ArchiScan-Nusantara-Singhasari/blob/main/README.md) |
| Sumber Dataset (Roboflow) | [https://universe.roboflow.com/datacandi/dataset-candi/dataset/35](https://universe.roboflow.com/datacandi/dataset-candi/dataset/35) |

---

## Table of Contents

- [Overview](#overview)
  - [Academic Context](#academic-context)
  - [Project Highlights](#project-highlights)
- [Live Demo](#live-demo)
  - [Application Features](#application-features)
  - [Application Preview](#application-preview)
- [Dataset](#dataset)
  - [Dataset Information](#dataset-information)
  - [Preprocessing and Augmentation](#preprocessing-and-augmentation)
  - [Class Distribution](#class-distribution)
  - [Data Distribution Visualization](#data-distribution-visualization)
  - [Class Imbalance Handling](#class-imbalance-handling)
- [Models Architecture](#models-architecture)
  - [1. ResNet50](#1-resnet50-residual-network)
  - [2. InceptionV3](#2-inceptionv3-inception-network)
  - [Training Configuration](#training-configuration)
- [Performance Comparison](#performance-comparison)
  - [Overall Accuracy Comparison](#overall-accuracy-comparison)
  - [Performance Visualization](#performance-visualization)
  - [Accuracy and Loss Visualization](#accuracy-and-loss-visualization)
- [Detailed Per-Class Performance](#detailed-per-class-performance)
- [Error Analysis](#error-analysis)
  - [ResNet50 (Best Model) - Detailed Analysis](#resnet50-best-model---detailed-analysis)
  - [InceptionV3 - Error Analysis](#inceptionv3---error-analysis)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Limitations and Future Work](#limitations-and-future-work)
- [Author](#author)

---

## Overview

**ArchiScan Nusantara** adalah sistem klasifikasi citra berbasis *deep learning* untuk mengidentifikasi tiga candi peninggalan **Kerajaan Singhasari** di Jawa Timur: **Candi Jago**, **Candi Kidal**, dan **Candi Singosari**.

Proyek ini membandingkan dua arsitektur CNN berbasis *transfer learning*, yaitu **ResNet50** dan **InceptionV3**. Hasilnya di-deploy sebagai aplikasi web interaktif dengan **Streamlit**, dilengkapi visualisasi **Grad-CAM** (*Explainable AI*) untuk memperlihatkan area citra yang menjadi fokus model dalam mengambil keputusan.

### Academic Context

Proyek ini dikerjakan sebagai bagian dari mata kuliah **Machine Learning A**, Program Studi Informatika, **Universitas Muhammadiyah Malang (UMM)**, dengan fokus pada:

- Penerapan **transfer learning** (bobot *pre-trained* ImageNet) untuk klasifikasi citra bangunan cagar budaya
- Perbandingan performa **ResNet50 vs InceptionV3** pada dataset dan konfigurasi training yang sama
- **Augmentasi data** pada data latih untuk memperkaya variasi citra
- Evaluasi menyeluruh melalui *classification report*, *confusion matrix*, serta kurva *accuracy* dan *loss*
- Penerapan **Explainable AI (Grad-CAM)** untuk menginterpretasikan prediksi model
- Deployment model menjadi aplikasi web yang dapat diakses publik

### Project Highlights

| Aspek | Detail |
|---|---|
| Tugas | Klasifikasi citra multi-kelas (3 kelas candi) |
| Model | ResNet50 dan InceptionV3 (transfer learning, backbone frozen) |
| Input | Citra RGB 224 × 224 piksel |
| Dataset | Roboflow Universe, 1.439 citra asli, menjadi 5.491 citra setelah augmentasi data latih |
| Akurasi Test | **100%** (214 citra) untuk kedua model |
| Explainable AI | Grad-CAM dengan pengaturan transparansi heatmap |
| Callback | EarlyStopping, ReduceLROnPlateau, ModelCheckpoint |
| Deployment | Streamlit Cloud |

---

## Live Demo

Coba aplikasinya langsung tanpa instalasi:

<p align="center">
  <b><a href="https://archiscan-nusantara.streamlit.app/">https://archiscan-nusantara.streamlit.app/</a></b>
</p>

### Application Features

| Fitur | Keterangan |
|---|---|
| Pilihan arsitektur | Memilih model **ResNet50** atau **InceptionV3** melalui panel samping |
| Unggah foto | Mendukung format JPG, JPEG, dan PNG (maksimal 200 MB per file) |
| Hasil prediksi | Menampilkan model aktif, kelas hasil prediksi, tingkat keyakinan (*confidence*), dan waktu inferensi |
| Grad-CAM | Peta panas yang menunjukkan bagian citra yang dikenali model, dengan slider transparansi (0.10 hingga 0.80) |
| Distribusi probabilitas | Probabilitas prediksi untuk setiap kelas candi |
| Sekilas tentang candi | Informasi lokasi, perkiraan tahun pembangunan, dan ciri khas arsitektur |
| Bandingkan 2 Model | Perbandingan hasil ResNet50 dan InceptionV3 pada foto yang sama |
| Sejarah Candi dan Cara Kerja | Tab informasi tentang latar belakang candi dan alur kerja sistem |

### Application Preview

**Halaman utama**
<img width="953" height="408" alt="app_01_beranda" src="https://github.com/user-attachments/assets/db0f75ea-a759-4bcd-afaa-81558e8a7296" />
<h1 align="center">ArchiScan Nusantara</h1>


<br>

**Hasil klasifikasi**

Contoh hasil pada model ResNet50: foto diprediksi sebagai Candi Singosari dengan keyakinan 99.34%.

<img width="953" height="450" alt="app_02_hasil" src="https://github.com/user-attachments/assets/f2932178-49a4-470d-9587-b788142abf5c" />


<br>

**Visualisasi Grad-CAM dan distribusi probabilitas**

<p align="center">
  <img src="app_03_gradcam.png" alt="Visualisasi Grad-CAM dan distribusi probabilitas" width="900">
</p>
<img width="739" height="372" alt="app_gradcam_zoom" src="https://github.com/user-attachments/assets/5c91d594-bc1c-4c16-90b7-b1fc293c0b45" />

<img width="2600" height="960" alt="dataset_distribution" src="https://github.com/user-attachments/assets/f641fd47-649d-40b6-82e4-36ed1f8bf0c2" />


<br>

**Informasi singkat candi**

<img width="953" height="463" alt="app_04_sejarah" src="https://github.com/user-attachments/assets/7b79f79b-d79b-4b1b-a21b-6d7d4fb5b3aa" />

---

## Dataset

### Dataset Information

Dataset berasal dari **Roboflow Universe** (*Dataset Candi*, versi 35, format YOLOv8):

**[https://universe.roboflow.com/datacandi/dataset-candi/dataset/35](https://universe.roboflow.com/datacandi/dataset-candi/dataset/35)**

| Kelas | Deskripsi |
|---|---|
| `candi_jago` | Candi Jago, Tumpang, Malang |
| `candi_kidal` | Candi Kidal, Tumpang, Malang |
| `candi_singosari` | Candi Singosari, Singosari, Malang |

| Split | Citra Asli | Setelah Augmentasi |
|---|---:|---:|
| Train | 1.013 | **5.065** |
| Validation | 212 | 212 |
| Test | 214 | 214 |
| **Total** | **1.439** | **5.491** |

> Dataset asli berformat *object detection* (YOLOv8). Untuk keperluan klasifikasi, setiap citra diberi satu label berdasarkan **objek dengan luas *bounding box* terbesar** pada file label-nya.

### Preprocessing and Augmentation

Pipeline preprocessing dijalankan di notebook ([`Candi.ipynb`](https://github.com/Ika-byte/ArchiScan-Nusantara-Singhasari/blob/main/Candi.ipynb)):

1. Membaca nama kelas dari `data.yaml`
2. Mengonversi struktur dataset menjadi folder klasifikasi `train/`, `valid/`, `test/` per kelas
3. Menerapkan **augmentasi 1:4** (1 citra asli menghasilkan 4 citra baru) **khusus data train** menggunakan Albumentations
4. Menyimpan dataset siap latih sebagai `dataset_ready.zip`

| No | Augmentasi | Parameter |
|:---:|---|---|
| 1 | Horizontal Flip | p = 1.0 |
| 2 | Rotate | limit ±15° |
| 3 | Random Brightness/Contrast | brightness ±0.2, contrast ±0.2 |
| 4 | Affine (zoom dan geser) | scale 0.88 hingga 1.12, translate 5% |

Data *validation* dan *test* **tidak diaugmentasi** agar evaluasi tetap murni.

### Class Distribution

| Kelas | Train Asli | Train + Augmentasi | Validation | Test |
|---|---:|---:|---:|---:|
| `candi_jago` | 381 | 1.905 | 52 | 57 |
| `candi_kidal` | 267 | 1.335 | 90 | 102 |
| `candi_singosari` | 365 | 1.825 | 70 | 55 |
| **Total** | **1.013** | **5.065** | **212** | **214** |

### Data Distribution Visualization

<img width="2600" height="960" alt="dataset_distribution" src="https://github.com/user-attachments/assets/8e087caa-b92d-48e8-895d-8f4b444f48c0" />


### Class Imbalance Handling

- Pada data latih, `candi_jago` adalah kelas terbanyak (381 citra asli) dan `candi_kidal` paling sedikit (267 citra asli), dengan rasio sekitar **1.43 : 1**. Ini tergolong ketidakseimbangan ringan.
- Augmentasi diterapkan **seragam (1:4) pada semua kelas**, sehingga proporsi antar kelas tetap terjaga.
- Tidak digunakan *class weight* atau *resampling* tambahan.
- Pada data test, `candi_kidal` justru kelas terbanyak (102 citra). Seluruh kelas tetap mencapai precision, recall, dan F1-score 1.0000, sehingga ketidakseimbangan ini **tidak berdampak** pada hasil evaluasi.

---

## Models Architecture

Kedua model memakai pola yang sama: *backbone* **pre-trained ImageNet** yang **dibekukan (frozen)** sebagai *feature extractor*, lalu ditambah *classification head* yang dilatih dari awal. *Preprocessing* bawaan masing-masing arsitektur (`preprocess_input`) sudah tertanam di dalam model.

**Classification head (identik untuk kedua model):**

```
Input (224 × 224 × 3)
   ↓
preprocess_input (ResNet50 / InceptionV3)
   ↓
Backbone ImageNet (frozen)
   ↓
GlobalAveragePooling2D
   ↓
BatchNormalization
   ↓
Dense(256, activation='relu')
   ↓
Dropout(0.3)
   ↓
Dense(3, activation='softmax')
```

### 1. ResNet50 (Residual Network)

- *Deep residual network* 50 lapisan dengan **skip connection** yang mengatasi masalah *vanishing gradient*
- Efektif mengekstraksi fitur struktur batu candi secara mendalam
- **Epoch berjalan:** 6 (dihentikan otomatis oleh EarlyStopping), bobot terbaik dari **epoch 2**
- **File model:** `model_resnet50.keras` (sekitar 101 MB)

### 2. InceptionV3 (Inception Network)

- Menggunakan modul **Inception** yang memproses konvolusi dengan beberapa ukuran filter sekaligus (multi-skala)
- Efektif mengenali detail ukiran relief maupun bentuk keseluruhan bangunan dari berbagai sudut pandang
- **Epoch berjalan:** 8 (dihentikan otomatis oleh EarlyStopping), bobot terbaik dari **epoch 4**
- **File model:** `model_inceptionv3.keras` (sekitar 95 MB)

### Training Configuration

| Parameter | Nilai |
|---|---|
| Ukuran input | 224 × 224 |
| Batch size | 32 |
| Maksimum epoch | 15 |
| Optimizer | Adam (learning rate awal 1e-3) |
| Loss function | Categorical Crossentropy |
| Metrik | Accuracy |
| Random seed (train) | 42 |
| EarlyStopping | monitor `val_loss`, patience 4, `restore_best_weights=True` |
| ReduceLROnPlateau | monitor `val_loss`, factor 0.2, patience 2, min_lr 1e-6 |
| ModelCheckpoint | monitor `val_accuracy`, `save_best_only=True` |

---

## Performance Comparison

### Overall Accuracy Comparison

Evaluasi pada **data test (214 citra)** yang tidak pernah dilihat saat training:

| Model | Test Accuracy | Macro Avg F1 | Weighted Avg F1 | Epoch Berjalan | Epoch Terbaik | Ukuran File |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **ResNet50** (terbaik) | **100.00%** | 1.0000 | 1.0000 | 6 | 2 | sekitar 101 MB |
| InceptionV3 | **100.00%** | 1.0000 | 1.0000 | 8 | 4 | sekitar 95 MB |

> Kedua model menghasilkan akurasi test yang sama. **ResNet50** dipilih sebagai model terbaik karena kurvanya lebih stabil: *validation accuracy* tetap 1.0000 di seluruh epoch, sedangkan InceptionV3 sempat turun ke 0.9953 pada dua epoch terakhir.

### Performance Visualization

**Confusion matrix pada data test (214 citra)**

<p align="center">
  <img src="cm_resnet50.png" alt="Confusion Matrix ResNet50" width="420">
  &nbsp;&nbsp;
  <img src="cm_inceptionv3.png" alt="Confusion Matrix InceptionV3" width="420">
</p>

<p align="center"><sub>Kiri: ResNet50 &nbsp;|&nbsp; Kanan: InceptionV3</sub></p>

<br>

**Perbandingan *validation loss* per epoch (skala log)**

<p align="center">
  <img src="val_loss_comparison.png" alt="Perbandingan Validation Loss" width="700">
</p>

### Accuracy and Loss Visualization

#### ResNet50

<p align="center">
  <img src="chart_resnet50.png" alt="ResNet50 Accuracy and Loss" width="850">
</p>

| Epoch | Train Acc | Train Loss | Val Acc | Val Loss | Learning Rate |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.9915 | 0.0466 | 1.0000 | 3.2e-3 | 1e-3 |
| **2 (terbaik)** | 0.9986 | 0.0096 | 1.0000 | **4.9e-5** | 1e-3 |
| 3 | 0.9976 | 0.0145 | 1.0000 | 2.7e-3 | 1e-3 |
| 4 | 0.9986 | 0.0048 | 1.0000 | 1.2e-4 | 1e-3 |
| 5 | 0.9992 | 0.0042 | 1.0000 | 2.0e-4 | 2e-4 |
| 6 | 0.9988 | 0.0028 | 1.0000 | 8.0e-4 | 2e-4 |

Epoch terbaik adalah epoch dengan *val loss* terendah, yaitu bobot yang dipulihkan oleh `restore_best_weights`.

**Observasi:** *Validation accuracy* stabil di 1.0000 sepanjang training dan *train loss* menurun konsisten dari 0.0466 ke 0.0028. EarlyStopping menghentikan training di epoch 6 setelah *val loss* tidak membaik selama 4 epoch berturut-turut.

<br>

#### InceptionV3

<p align="center">
  <img src="chart_inceptionv3.png" alt="InceptionV3 Accuracy and Loss" width="850">
</p>

| Epoch | Train Acc | Train Loss | Val Acc | Val Loss | Learning Rate |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.9895 | 0.0410 | 1.0000 | 2.0e-3 | 1e-3 |
| 2 | 0.9959 | 0.0260 | 1.0000 | 2.1e-4 | 1e-3 |
| 3 | 0.9980 | 0.0104 | 1.0000 | 2.2e-4 | 1e-3 |
| **4 (terbaik)** | 0.9970 | 0.0121 | 1.0000 | **1.0e-6** | 1e-3 |
| 5 | 0.9966 | 0.0267 | 1.0000 | 8.5e-4 | 1e-3 |
| 6 | 0.9962 | 0.0223 | 1.0000 | 1.1e-5 | 1e-3 |
| 7 | 0.9982 | 0.0102 | 0.9953 | 6.1e-3 | 2e-4 |
| 8 | 0.9994 | 0.0025 | 0.9953 | 1.18e-2 | 2e-4 |

**Observasi:** *Validation accuracy* bertahan 1.0000 hingga epoch 6, lalu turun ke 0.9953 (setara 1 salah dari 212 citra validasi) pada epoch 7 dan 8, bersamaan dengan naiknya *val loss*. Pola ini adalah tanda awal **overfitting**. EarlyStopping menghentikan training di epoch 8 dan memulihkan bobot terbaik dari epoch 4.

---

## Detailed Per-Class Performance

Hasil `classification report` pada data test (identik untuk kedua model):

```
                 precision    recall  f1-score   support

     candi_jago     1.0000    1.0000    1.0000        57
    candi_kidal     1.0000    1.0000    1.0000       102
candi_singosari     1.0000    1.0000    1.0000        55

       accuracy                         1.0000       214
      macro avg     1.0000    1.0000    1.0000       214
   weighted avg     1.0000    1.0000    1.0000       214
```

### 1. Candi Jago

| Metrik | ResNet50 | InceptionV3 |
|---|:---:|:---:|
| Precision | 1.0000 | 1.0000 |
| Recall | 1.0000 | 1.0000 |
| F1-Score | 1.0000 | 1.0000 |
| Support | 57 | 57 |

### 2. Candi Kidal

| Metrik | ResNet50 | InceptionV3 |
|---|:---:|:---:|
| Precision | 1.0000 | 1.0000 |
| Recall | 1.0000 | 1.0000 |
| F1-Score | 1.0000 | 1.0000 |
| Support | 102 | 102 |

### 3. Candi Singosari

| Metrik | ResNet50 | InceptionV3 |
|---|:---:|:---:|
| Precision | 1.0000 | 1.0000 |
| Recall | 1.0000 | 1.0000 |
| F1-Score | 1.0000 | 1.0000 |
| Support | 55 | 55 |

---

## Error Analysis

### ResNet50 (Best Model) - Detailed Analysis

#### Confusion Patterns

| True Label | Predicted | Error Count | Percentage |
|---|---|:---:|:---:|
| Candi Jago | Candi Kidal | 0 | 0% |
| Candi Jago | Candi Singosari | 0 | 0% |
| Candi Kidal | Candi Jago | 0 | 0% |
| Candi Kidal | Candi Singosari | 0 | 0% |
| Candi Singosari | Candi Jago | 0 | 0% |
| Candi Singosari | Candi Kidal | 0 | 0% |

**Total kesalahan prediksi pada data test: 0 dari 214 citra.**

#### Confusion Matrix Visualization

| Label Aktual \ Prediksi | candi_jago | candi_kidal | candi_singosari |
|---|:---:|:---:|:---:|
| **candi_jago** | 57 | 0 | 0 |
| **candi_kidal** | 0 | 102 | 0 |
| **candi_singosari** | 0 | 0 | 55 |

<p align="center">
  <img src="cm_resnet50.png" alt="Confusion Matrix ResNet50" width="500">
</p>

#### Key Insights

1. **Tidak ada kesalahan klasifikasi.** Seluruh 214 citra test diprediksi benar dan matriks hanya terisi pada diagonal utama.
2. **Seluruh kelas terpisah dengan baik**, termasuk `candi_jago` dan `candi_kidal` yang berlokasi di kecamatan yang sama (Tumpang).
3. **Kelas dengan jumlah lebih sedikit tidak dirugikan.** `candi_jago` (57) dan `candi_singosari` (55) tetap mencapai recall 1.0000 meski jauh lebih sedikit dari `candi_kidal` (102).
4. **Validation accuracy 1.0000 di seluruh epoch**, tanpa satu pun kesalahan pada 212 citra validasi.

#### Training Stability Analysis

| Indikator | Hasil | Interpretasi |
|---|---|---|
| Val Accuracy | 1.0000 di semua epoch | Stabil |
| Val Loss | 4.9e-5 hingga 3.2e-3 | Sangat rendah, tanpa lonjakan |
| Train Loss | 0.0466 menjadi 0.0028 | Konvergen |
| Gap Train vs Val Loss | Tidak melebar | Tidak ada tanda overfitting |
| Konvergensi | EarlyStopping di epoch 6 | Efisien |

#### Error Analysis Visualization

<p align="center">
  <img src="chart_resnet50.png" alt="ResNet50 Training Curves" width="850">
</p>

---

### InceptionV3 - Error Analysis

#### Confusion Matrix Visualization

| Label Aktual \ Prediksi | candi_jago | candi_kidal | candi_singosari |
|---|:---:|:---:|:---:|
| **candi_jago** | 57 | 0 | 0 |
| **candi_kidal** | 0 | 102 | 0 |
| **candi_singosari** | 0 | 0 | 55 |

<p align="center">
  <img src="cm_inceptionv3.png" alt="Confusion Matrix InceptionV3" width="500">
</p>

#### Confusion Matrix Highlights

- **0 kesalahan** dari 214 citra test
- Precision, recall, dan F1-score bernilai 1.0000 untuk ketiga kelas

#### Training Stability Analysis

- *Validation accuracy* 1.0000 pada epoch 1 hingga 6, lalu turun ke **0.9953** pada epoch 7 dan 8 (1 citra salah dari 212 citra validasi)
- *Validation loss* naik dari mendekati 0 menjadi sekitar 0.0118 pada epoch 8, sementara *train loss* terus turun
- Kesimpulan: terdapat **indikasi awal overfitting** pada epoch akhir, yang berhasil diredam oleh `EarlyStopping` dengan `restore_best_weights=True` (bobot epoch 4 dipulihkan)

#### Error Analysis Visualization

<p align="center">
  <img src="chart_inceptionv3.png" alt="InceptionV3 Training Curves" width="850">
</p>

---

## Project Structure

```
ArchiScan-Nusantara-Singhasari/
├── app.py                      # Aplikasi web Streamlit
├── requirements.txt            # Daftar dependensi
├── Candi.ipynb                 # Notebook: preprocessing, augmentasi, training, evaluasi
├── model_resnet50.keras        # Model ResNet50 terlatih
├── model_inceptionv3.keras     # Model InceptionV3 terlatih
├── cm_resnet50.png             # Confusion matrix ResNet50
├── cm_inceptionv3.png          # Confusion matrix InceptionV3
├── chart_resnet50.png          # Kurva accuracy dan loss ResNet50
├── chart_inceptionv3.png       # Kurva accuracy dan loss InceptionV3
├── dataset_distribution.png    # Visualisasi distribusi dataset
├── val_loss_comparison.png     # Perbandingan validation loss kedua model
├── app_01_beranda.png          # Tangkapan layar: halaman utama
├── app_02_hasil.png            # Tangkapan layar: hasil klasifikasi
├── app_03_gradcam.png          # Tangkapan layar: Grad-CAM dan probabilitas
├── app_gradcam_zoom.png        # Tangkapan layar: detail Grad-CAM
├── app_04_sejarah.png          # Tangkapan layar: informasi candi
├── .gitattributes
├── .gitignore
└── README.md
```

---

## How to Run

### 1. Gunakan versi online

Buka [https://archiscan-nusantara.streamlit.app/](https://archiscan-nusantara.streamlit.app/).

### 2. Jalankan aplikasi Streamlit secara lokal

```bash
# Clone repository
git clone https://github.com/Ika-byte/ArchiScan-Nusantara-Singhasari.git
cd ArchiScan-Nusantara-Singhasari

# (opsional) jika file model disimpan dengan Git LFS
git lfs pull

# Install dependensi dan jalankan aplikasi
pip install -r requirements.txt
streamlit run app.py
```

### 3. Gunakan model langsung lewat Python

```python
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing import image

CLASS_NAMES = ["candi_jago", "candi_kidal", "candi_singosari"]

model = keras.models.load_model("model_resnet50.keras")

img = image.load_img("contoh_candi.jpg", target_size=(224, 224))
x = np.expand_dims(image.img_to_array(img), axis=0)

pred = model.predict(x)
print(f"Prediksi  : {CLASS_NAMES[np.argmax(pred)]}")
print(f"Confidence: {np.max(pred) * 100:.2f}%")
```

> **Catatan:** `preprocess_input` bawaan ResNet50 dan InceptionV3 sudah tertanam di dalam model, sehingga citra cukup di-resize ke 224 × 224 tanpa normalisasi tambahan.

### 4. Latih ulang di Google Colab

1. Buka notebook di Google Colab: [Open In Colab](https://colab.research.google.com/drive/17gmdLa95yWB8nJEvIgciuUigSNJcPpuR?usp=sharing)
2. Unduh dataset dari [Roboflow](https://universe.roboflow.com/datacandi/dataset-candi/dataset/35) dalam format **YOLOv8**
3. Simpan dataset di Google Drive sesuai path pada notebook
4. Jalankan semua sel secara berurutan

Notebook yang sama juga tersedia di repository: [`Candi.ipynb`](https://github.com/Ika-byte/ArchiScan-Nusantara-Singhasari/blob/main/Candi.ipynb).

---

## Limitations and Future Work

**Keterbatasan**

- Akurasi 100% pada 214 citra test belum tentu mencerminkan performa di dunia nyata. Foto dengan sudut ekstrem, pencahayaan buruk, atau terhalang objek lain mungkin menghasilkan hasil berbeda. Perlu dipastikan juga tidak ada citra yang sangat mirip (*near-duplicate*) antar split dataset.
- Pada contoh Grad-CAM di aplikasi, area dengan aktivasi tertinggi berada di langit dan latar, bukan pada bangunan candi. Model berpotensi memanfaatkan konteks latar sebagai petunjuk. Hal ini perlu dikaji lebih lanjut dengan lebih banyak sampel Grad-CAM dan foto dengan latar yang bervariasi.
- Model hanya mengenali **3 kelas**. Foto candi lain atau objek non-candi tetap akan diklasifikasikan ke salah satu dari tiga kelas tersebut.
- Laporan test diperoleh dari bobot terbaik di memori (`restore_best_weights`), sedangkan file `.keras` disimpan oleh `ModelCheckpoint` berdasarkan `val_accuracy` tertinggi (tercapai sejak epoch 1). Untuk konsistensi, disarankan mengevaluasi ulang file `.keras` yang di-deploy pada data test.

**Pengembangan selanjutnya**

- Menambah kelas candi lain di Jawa Timur
- Menambah kelas "bukan candi" (*unknown*) untuk menolak input di luar domain
- Menguji model pada foto dari sumber dan kondisi yang berbeda
- Analisis Grad-CAM yang lebih sistematis pada seluruh data test
- Fine-tuning sebagian layer *backbone*

---

## Author

**Ika Kurniati**

- NIM: 202310370311381
- Kelas: Machine Learning A
- Program Studi Informatika, Universitas Muhammadiyah Malang (UMM)
- GitHub: [@Ika-byte](https://github.com/Ika-byte)

---

<p align="center">
  <b>ArchiScan Nusantara</b><br>
  <a href="https://archiscan-nusantara.streamlit.app/">Live Demo</a> &nbsp;·&nbsp;
  <a href="https://colab.research.google.com/drive/17gmdLa95yWB8nJEvIgciuUigSNJcPpuR?usp=sharing">Google Colab</a> &nbsp;·&nbsp;
  <a href="https://github.com/Ika-byte/ArchiScan-Nusantara-Singhasari">Repository</a> &nbsp;·&nbsp;
  <a href="https://universe.roboflow.com/datacandi/dataset-candi/dataset/35">Dataset</a>
</p>
