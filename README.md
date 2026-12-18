# 🧠 Image Classification with ResNet50 (Keras 3)

## 📋 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Models Architecture](#models-architecture)
- [Performance Comparison](#performance-comparison)
- [Key Features](#key-features)
- [Installation](#installation)
- [Usage](#usage)
- [Results & Analysis](#results--analysis)
- [Live Demo](#live-demo)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [Contributors](#contributors)

---

## Overview
Proyek ini merupakan implementasi *Deep Learning* untuk tugas **Klasifikasi Citra (Image Classification) 3 Kelas** menggunakan pendekatan *Transfer Learning* dengan arsitektur **ResNet50**. Model dibangun dan disimpan menggunakan **Keras versi 3.15.1** (disimpan pada `2026-12-16`) dengan format fungsional (`keras.src.models.functional`).

---

## Dataset
- **Nama Dataset:** `[Isi Nama Dataset, misal: Rice Leaf Disease / Skin Cancer / dll.]`
- **Jumlah Kelas:** 3 Kelas (`dense_1` output units: 3)[cite: 5]
  - Kelas 0: `[Nama Kelas 0]`
  - Kelas 1: `[Nama Kelas 1]`
  - Kelas 2: `[Nama Kelas 2]`
- **Ukuran Input Gambar:** `224 x 224 x 3` (RGB)[cite: 5]
- **Pembagian Data:** `[misal: 80% Training / 10% Validation / 10% Testing]`
- **Preprocessing:** Normalisasi/centering sesuai standar ResNet50 (Caffe style BGR channel reordering & zero-centering dengan nilai mean `[103.939, 116.779, 123.680]`)[cite: 5].

---

## Models Architecture
Model menggunakan **ResNet50** sebagai *backbone* (seluruh layer konvolusi pada base model dibekukan / `trainable: false`) yang dihubungkan dengan *custom classification head* di bagian akhir (`trainable: true`)[cite: 5]:

| Layer | Konfigurasi / Output Shape | Keterangan |
| :--- | :--- | :--- |
| **InputLayer** | `(None, 224, 224, 3)` | Input gambar `float32` |
| **Preprocessing** | `GetItem` + `Stack` + `Add` | Konversi RGB ke BGR & pengurangan mean ImageNet |
| **ResNet50 Backbone** | `conv1` s.d. `conv5_block3_out` | *Frozen* (`trainable: false`) |
| **GlobalAveragePooling2D** | `(None, 2048)` | Mereduksi dimensi spasial menjadi vektor 1D |
| **BatchNormalization** | `(None, 2048)` | Menstabilkan distribusi aktivasi (`momentum=0.99`, `eps=0.001`) |
| **Dense** | `(None, 256)` | Aktivasi `ReLU` |
| **Dropout** | `rate = 0.3` | Regularisasi untuk mencegah *overfitting* |
| **Dense (Output)** | `(None, 3)` | Aktivasi `Softmax` untuk klasifikasi 3 kelas |

**Konfigurasi Training (Compile Config):**
- **Optimizer:** `Adam` (`learning_rate = 0.001`, `beta_1 = 0.9`, `beta_2 = 0.999`, `epsilon = 1e-07`)[cite: 5]
- **Loss Function:** `categorical_crossentropy`[cite: 5]
- **Metrics:** `accuracy`[cite: 5]
- **JIT Compile:** `True`[cite: 5]

---

## Performance Comparison
Berikut adalah perbandingan performa model ResNet50 dengan model pembanding lainnya (jika ada):

| Model | Accuracy | Precision | Recall | F1-Score | Val Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet50 (This Model)** | `[XX.X%]` | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[0.XX]` |
| `[Model Pembanding 1]` | `[XX.X%]` | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[0.XX]` |
| `[Model Pembanding 2]` | `[XX.X%]` | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[0.XX]` |

---

## Key Features
- **Transfer Learning Efisien:** Memanfaatkan bobot *pre-trained* ResNet50 yang dibekukan untuk ekstraksi fitur yang kuat[cite: 5].
- **Built-in Preprocessing:** Proses konversi channel dan normalisasi mean sudah tertanam langsung di dalam *graph* model (`input_layer` → `get_item` → `stack` → `add`)[cite: 5].
- **Regularisasi Ganda:** Menggunakan kombinasi `BatchNormalization` dan `Dropout (0.3)` pada *classification head* untuk menjaga generalisasi model[cite: 5].
- **Kompatibel dengan Keras 3:** Disimpan dalam format modern Keras (`config.json`, `metadata.json`, `model.weights.h5`)[cite: 5].

---

## Installation

1. **Clone repository ini:**
   ```bash
   git clone [https://github.com/](https://github.com/)[username]/[nama-repo].git
   cd [nama-repo]
