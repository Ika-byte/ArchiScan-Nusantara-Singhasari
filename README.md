# 🏛️ ArchiScan Nusantara

### Klasifikasi Candi Peninggalan Singhasari Berbasis Deep Learning (ResNet50 & InceptionV3)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://archiscan-nusantara.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-100%25-brightgreen)
![Classes](https://img.shields.io/badge/Classes-3-informational)

> 🔗 **Live Demo:** [https://archiscan-nusantara.streamlit.app/](https://archiscan-nusantara.streamlit.app/)

---

## 📑 Table of Contents

- [Overview](#-overview)
  - [Academic Context](#academic-context)
  - [Project Highlights](#project-highlights)
- [Live Demo](#-live-demo)
- [Dataset](#-dataset)
  - [Dataset Information](#dataset-information)
  - [Class Distribution](#class-distribution)
  - [Data Distribution Visualization](#data-distribution-visualization)
  - [Class Imbalance Handling](#class-imbalance-handling)
- [Models Architecture](#-models-architecture)
  - [ResNet50](#1-resnet50-residual-network)
  - [InceptionV3](#2-inceptionv3-inception-network)
- [Performance Comparison](#-performance-comparison)
  - [Overall Accuracy Comparison](#overall-accuracy-comparison)
  - [Performance Visualization](#performance-visualization)
  - [Accuracy and Loss Visualization](#accuracy-and-loss-visualization)
- [Detailed Per-Class Performance](#-detailed-per-class-performance)
- [Error Analysis](#-error-analysis)
  - [ResNet50 (Best Model) - Detailed Analysis](#resnet50-best-model---detailed-analysis)
  - [InceptionV3 - Error Analysis](#inceptionv3---error-analysis)
- [Project Structure](#-project-structure)
- [How to Run](#-how-to-run)
- [Limitations and Future Work](#-limitations-and-future-work)

---

## 🎯 Overview

**ArchiScan Nusantara** adalah sistem klasifikasi citra berbasis *deep learning* yang mengenali tiga candi peninggalan era Singhasari di wilayah Malang, Jawa Timur: **Candi Jago**, **Candi Kidal**, dan **Candi Singosari**. Sistem ini dibangun dengan pendekatan *transfer learning* menggunakan dua arsitektur CNN populer, yaitu **ResNet50** dan **InceptionV3**, lalu dideploy sebagai aplikasi web interaktif menggunakan **Streamlit**.

### Academic Context

Proyek ini dikembangkan sebagai bagian dari studi *computer vision* dengan fokus pada:

- Penerapan **transfer learning** pada klasifikasi citra bangunan cagar budaya
- Perbandingan performa dua arsitektur CNN (ResNet50 vs InceptionV3) pada dataset yang sama
- Evaluasi menyeluruh menggunakan *classification report*, *confusion matrix*, serta kurva *accuracy* dan *loss*
- Deployment model ke aplikasi web agar dapat digunakan langsung oleh publik

### Project Highlights

| Aspek | Detail |
|---|---|
| 🎯 **Tugas** | Klasifikasi citra multi-kelas (3 kelas) |
| 🧠 **Model** | ResNet50 dan InceptionV3 (transfer learning) |
| 📐 **Input** | Citra RGB 224 × 224 piksel |
| 🏆 **Akurasi** | 100% pada data evaluasi (214 citra) untuk kedua model |
| 🌐 **Deployment** | Streamlit Cloud |
| 💾 **Format Model** | `.keras` (Keras 3) |

---

## 🚀 Live Demo

Coba aplikasinya langsung tanpa instalasi:

### 👉 [https://archiscan-nusantara.streamlit.app/](https://archiscan-nusantara.streamlit.app/)

Unggah foto candi, lalu sistem akan memprediksi apakah foto tersebut adalah **Candi Jago**, **Candi Kidal**, atau **Candi Singosari**.

---

## 📊 Dataset

### Dataset Information

Dataset terdiri atas citra tiga candi bersejarah di Malang Raya:

| Kelas | Deskripsi |
|---|---|
| `candi_jago` | Candi Jago, Tumpang, Malang |
| `candi_kidal` | Candi Kidal, Tumpang, Malang |
| `candi_singosari` | Candi Singosari, Singosari, Malang |

- **Jumlah kelas:** 3
- **Ukuran input model:** 224 × 224 × 3
- **Jumlah data evaluasi:** 214 citra

### Class Distribution

Distribusi data pada set evaluasi (sesuai kolom *support* pada classification report):

| Kelas | Jumlah Citra | Persentase |
|---|---|---|
| `candi_jago` | 57 | 26.6% |
| `candi_kidal` | 102 | 47.7% |
| `candi_singosari` | 55 | 25.7% |
| **Total** | **214** | **100%** |

### Data Distribution Visualization

```
candi_jago       ██████████████░░░░░░░░░░░░░░░░░░░░░░░░░░  57  (26.6%)
candi_kidal      █████████████████████████████░░░░░░░░░░░  102 (47.7%)
candi_singosari  ██████████████░░░░░░░░░░░░░░░░░░░░░░░░░░  55  (25.7%)
```

### Class Imbalance Handling

Kelas `candi_kidal` memiliki jumlah citra terbanyak (102), sedangkan `candi_jago` dan `candi_singosari` memiliki sekitar 55 hingga 57 citra. Rasio terbesar terhadap terkecil adalah sekitar **1.85 : 1**, yang tergolong ketidakseimbangan ringan hingga sedang.

Hasil evaluasi menunjukkan bahwa ketidakseimbangan ini **tidak berdampak** pada performa: seluruh kelas, termasuk kelas minoritas, mencapai *precision*, *recall*, dan *F1-score* sebesar 1.0000.

---

## 🏗️ Models Architecture

Kedua model memakai pola yang sama: *backbone* pretrained yang **dibekukan (frozen)** sebagai *feature extractor*, lalu ditambah *classification head* yang dilatih dari awal.

**Classification head (identik untuk kedua model):**

```
Backbone (frozen)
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

**Konfigurasi training:**

| Parameter | Nilai |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Categorical Crossentropy |
| Metrik | Accuracy |
| Ukuran input | 224 × 224 × 3 |
| Dropout | 0.3 |

### 1. ResNet50 (Residual Network)

- Arsitektur *deep residual network* dengan **skip connection** yang mengatasi masalah *vanishing gradient*
- Terdiri atas 5 stage konvolusi (`conv1` sampai `conv5`) dengan blok *bottleneck*
- Seluruh layer *backbone* dibekukan, hanya *classification head* yang dilatih
- **Jumlah epoch:** 6
- **File model:** `model_resnet50.keras` (±101 MB)

### 2. InceptionV3 (Inception Network)

- Arsitektur dengan modul **Inception** yang memproses fitur pada beberapa skala kernel secara paralel
- Memiliki 11 blok *mixed* (`mixed0` sampai `mixed10`) yang menggabungkan cabang konvolusi dengan *concatenate*
- Seluruh layer *backbone* dibekukan, hanya *classification head* yang dilatih
- **Jumlah epoch:** 8
- **File model:** `model_inceptionv3.keras` (±95 MB)

---

## 📈 Performance Comparison

### Overall Accuracy Comparison

| Model | Accuracy | Macro Avg F1 | Weighted Avg F1 | Epoch | Ukuran File |
|---|---|---|---|---|---|
| **ResNet50** 🏆 | **100.00%** | 1.0000 | 1.0000 | 6 | ±101 MB |
| **InceptionV3** | **100.00%** | 1.0000 | 1.0000 | 8 | ±95 MB |

> Kedua model mencapai akurasi yang sama pada data evaluasi. **ResNet50** dipilih sebagai model terbaik karena kurva training yang lebih stabil (lihat [Training Stability Analysis](#training-stability-analysis)).

### Performance Visualization

Confusion matrix pada data evaluasi (214 citra):

| ResNet50 | InceptionV3 |
|:---:|:---:|
| <img src="03_Saved_Models_and_Charts/cm_resnet50.png" alt="Confusion Matrix ResNet50" width="420"> | <img src="03_Saved_Models_and_Charts/cm_inceptionv3.png" alt="Confusion Matrix InceptionV3" width="420"> |

### Accuracy and Loss Visualization

#### ResNet50

<p align="center">
  <img src="03_Saved_Models_and_Charts/chart_resnet50.png" alt="ResNet50 Accuracy and Loss" width="850">
</p>

| Metrik | Awal (Epoch 0) | Akhir (Epoch 5) |
|---|---|---|
| Train Accuracy | ±0.9915 | ±0.9988 |
| Val Accuracy | 1.0000 | 1.0000 |
| Train Loss | ±0.0465 | ±0.0028 |
| Val Loss | ±0.0032 | ±0.0008 |

**Observasi:** *Validation accuracy* stabil di 1.0000 sepanjang training, sedangkan *train accuracy* naik dari ±0.9915 ke ±0.9988. *Train loss* menurun konsisten dan *validation loss* tetap sangat rendah (di bawah 0.004).

#### InceptionV3

<p align="center">
  <img src="03_Saved_Models_and_Charts/chart_inceptionv3.png" alt="InceptionV3 Accuracy and Loss" width="850">
</p>

| Metrik | Awal (Epoch 0) | Akhir (Epoch 7) |
|---|---|---|
| Train Accuracy | ±0.9895 | ±0.9994 |
| Val Accuracy | 1.0000 | ±0.9953 |
| Train Loss | ±0.0410 | ±0.0025 |
| Val Loss | ±0.0020 | ±0.0118 |

**Observasi:** *Validation accuracy* bertahan di 1.0000 hingga epoch 5, kemudian turun ke ±0.9953 pada epoch 6 dan 7. Pada saat yang sama *validation loss* naik dari mendekati 0 menjadi ±0.0118 sementara *train loss* terus menurun. Pola ini adalah tanda awal **overfitting**.

---

## 🔍 Detailed Per-Class Performance

Hasil `classification report` untuk kedua model (identik):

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
|---|---|---|
| Precision | 1.0000 | 1.0000 |
| Recall | 1.0000 | 1.0000 |
| F1-Score | 1.0000 | 1.0000 |
| Support | 57 | 57 |

### 2. Candi Kidal

| Metrik | ResNet50 | InceptionV3 |
|---|---|---|
| Precision | 1.0000 | 1.0000 |
| Recall | 1.0000 | 1.0000 |
| F1-Score | 1.0000 | 1.0000 |
| Support | 102 | 102 |

### 3. Candi Singosari

| Metrik | ResNet50 | InceptionV3 |
|---|---|---|
| Precision | 1.0000 | 1.0000 |
| Recall | 1.0000 | 1.0000 |
| F1-Score | 1.0000 | 1.0000 |
| Support | 55 | 55 |

---

## 🔎 Error Analysis

### ResNet50 (Best Model) - Detailed Analysis

#### Confusion Patterns

| True Label | Predicted | Error Count | Percentage |
|---|---|---|---|
| Candi Jago | Candi Kidal | 0 | 0% |
| Candi Jago | Candi Singosari | 0 | 0% |
| Candi Kidal | Candi Jago | 0 | 0% |
| Candi Kidal | Candi Singosari | 0 | 0% |
| Candi Singosari | Candi Jago | 0 | 0% |
| Candi Singosari | Candi Kidal | 0 | 0% |

**Total kesalahan prediksi: 0 dari 214 citra.**

#### Confusion Matrix Visualization

| Label Aktual \ Prediksi | candi_jago | candi_kidal | candi_singosari |
|---|:---:|:---:|:---:|
| **candi_jago** | 57 | 0 | 0 |
| **candi_kidal** | 0 | 102 | 0 |
| **candi_singosari** | 0 | 0 | 55 |

<p align="center">
  <img src="03_Saved_Models_and_Charts/cm_resnet50.png" alt="Confusion Matrix ResNet50" width="500">
</p>

#### Key Insights

1. **Tidak ada kesalahan klasifikasi.** Seluruh 214 citra diprediksi dengan benar, dan matriks hanya terisi pada diagonal utama.
2. **Seluruh kelas terpisah dengan baik**, termasuk `candi_jago` dan `candi_kidal` yang berlokasi di kecamatan yang sama (Tumpang).
3. **Kelas minoritas tidak dirugikan.** `candi_jago` (57) dan `candi_singosari` (55) tetap mencapai recall 1.0000 meski jumlahnya jauh lebih sedikit dari `candi_kidal` (102).

#### Training Stability Analysis

| Indikator | Hasil | Interpretasi |
|---|---|---|
| Val Accuracy | 1.0000 di semua epoch | Stabil |
| Val Loss | < 0.004 di semua epoch | Sangat rendah dan konsisten |
| Gap Train vs Val Loss | Menyempit seiring epoch | Tidak ada tanda overfitting |
| Konvergensi | Tercapai dalam 6 epoch | Efisien |

#### Error Analysis Visualization

<p align="center">
  <img src="03_Saved_Models_and_Charts/chart_resnet50.png" alt="ResNet50 Training Curves" width="850">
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
  <img src="03_Saved_Models_and_Charts/cm_inceptionv3.png" alt="Confusion Matrix InceptionV3" width="500">
</p>

#### Confusion Matrix Highlights

- **0 kesalahan** dari 214 citra pada model tersimpan
- Precision, recall, dan F1-score bernilai 1.0000 untuk ketiga kelas

#### Training Stability Analysis

- *Validation accuracy* 1.0000 pada epoch 0 sampai 5
- Turun ke ±0.9953 pada epoch 6 dan 7
- *Validation loss* naik dari mendekati 0 ke ±0.0118 pada epoch akhir, sementara *train loss* terus turun
- Kesimpulan: terdapat **indikasi awal overfitting** pada epoch akhir. Penerapan *early stopping* atau *learning rate scheduling* dapat membantu menjaga stabilitas

#### Error Analysis Visualization

<p align="center">
  <img src="03_Saved_Models_and_Charts/chart_inceptionv3.png" alt="InceptionV3 Training Curves" width="850">
</p>

---

## 📁 Project Structure

```
.
├── 03_Saved_Models_and_Charts/
│   ├── model_resnet50.keras        # Model ResNet50 terlatih
│   ├── model_inceptionv3.keras     # Model InceptionV3 terlatih
│   ├── report_resnet50.txt         # Classification report ResNet50
│   ├── report_inceptionv3.txt      # Classification report InceptionV3
│   ├── cm_resnet50.png             # Confusion matrix ResNet50
│   ├── cm_inceptionv3.png          # Confusion matrix InceptionV3
│   ├── chart_resnet50.png          # Kurva accuracy & loss ResNet50
│   └── chart_inceptionv3.png       # Kurva accuracy & loss InceptionV3
└── README.md
```

---

## ⚙️ How to Run

### 1. Gunakan versi online

Buka [https://archiscan-nusantara.streamlit.app/](https://archiscan-nusantara.streamlit.app/).

### 2. Jalankan model secara lokal

```bash
# Clone repository
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>

# Install dependensi
pip install tensorflow numpy pillow
```

```python
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing import image

CLASS_NAMES = ["candi_jago", "candi_kidal", "candi_singosari"]

model = keras.models.load_model("03_Saved_Models_and_Charts/model_resnet50.keras")

img = image.load_img("contoh_candi.jpg", target_size=(224, 224))
x = np.expand_dims(image.img_to_array(img), axis=0)

pred = model.predict(x)
print(f"Prediksi : {CLASS_NAMES[np.argmax(pred)]}")
print(f"Confidence: {np.max(pred) * 100:.2f}%")
```

> **Catatan:** Preprocessing bawaan ResNet50 dan InceptionV3 sudah tertanam di dalam model, sehingga citra cukup di-resize ke 224 × 224 tanpa normalisasi tambahan.

---

## ⚠️ Limitations and Future Work

**Keterbatasan:**

- Akurasi 100% pada 214 citra evaluasi belum tentu mencerminkan performa di dunia nyata. Foto dengan sudut ekstrem, pencahayaan buruk, atau terhalang objek lain mungkin menghasilkan hasil yang berbeda
- Model hanya mengenali **3 kelas**. Foto candi lain, atau objek non-candi, akan tetap diklasifikasikan ke salah satu dari tiga kelas tersebut
- Terdapat ketidakseimbangan ringan antar kelas (rasio ±1.85 : 1)

**Pengembangan selanjutnya:**

- Menambah kelas candi lain di Jawa Timur
- Menambah kelas "bukan candi" / *unknown* untuk menolak input di luar domain
- Menguji model pada data dari sumber dan kondisi yang berbeda
- Menambahkan *early stopping* dan *fine-tuning* sebagian layer *backbone*
- Menampilkan *confidence score* dan visualisasi Grad-CAM pada aplikasi web

---

## 👤 Author

**[Nama Anda]**
GitHub: [@username](https://github.com/username)

---

<p align="center">
  <b>🏛️ ArchiScan Nusantara</b><br>
  <a href="https://archiscan-nusantara.streamlit.app/">Coba Demo Sekarang</a>
</p>
