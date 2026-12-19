# 🏛️ ArchiScan Nusantara

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://archiscan-nusantara.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Deep%20Learning-orange.svg)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red.svg)

**ArchiScan Nusantara** adalah aplikasi web berbasis *Deep Learning* untuk mengidentifikasi dan mengklasifikasikan citra arsitektur tradisional / bangunan bersejarah Nusantara menggunakan perbandingan dua arsitektur *Convolutional Neural Network* (CNN) berbasis *Transfer Learning*: **ResNet50** dan **InceptionV3**.

🌐 **Live Demo:** [https://archiscan-nusantara.streamlit.app/](https://archiscan-nusantara.streamlit.app/)

---

## 📋 Daftar Isi
1. [Deskripsi Proyek](#-deskripsi-proyek)
2. [Sumber Dataset & Pra-pemrosesan](#-sumber-dataset--pra-pemrosesan)
3. [Struktur Repositori](#-struktur-repositori)
4. [Deskripsi Model](#-deskripsi-model)
5. [Hasil & Analisis Perbandingan Model](#-hasil--analisis-perbandingan-model)
6. [Fitur Utama Aplikasi](#-fitur-utama-aplikasi)
7. [Panduan Instalasi & Menjalankan Secara Lokal](#-panduan-instalasi--menjalankan-secara-lokal)
8. [Tim Pengembang](#-tim-pengembang)

---

## 📖 Deskripsi Proyek

### Latar Belakang
Indonesia memiliki kekayaan arsitektur tradisional dan warisan budaya yang sangat beragam di berbagai daerah. Namun, identifikasi manual terhadap jenis atau gaya arsitektur tersebut sering kali membutuhkan pengetahuan khusus.

### Tujuan Pengembangan
Proyek ini dibuat untuk memenuhi **Ujian Akhir Praktikum (UAP) Machine Learning — Laboratorium Informatika, Universitas Muhammadiyah Malang (UMM)** dengan tujuan:
- Menerapkan dan membandingkan performa minimal dua model *Deep Learning* pada data citra.
- Menyediakan antarmuka web yang interaktif, responsif, dan mudah digunakan untuk melakukan prediksi citra secara *real-time*.
- Mendukung pelestarian dan edukasi terkait arsitektur Nusantara melalui pemanfaatan kecerdasan buatan.

---

## 📊 Sumber Dataset & Pra-pemrosesan

- **Sumber Dataset:** `[Isi sumber dataset Anda, misal: Kaggle / Roboflow / HuggingFace — cantumkan tautannya]`
- **Jenis Data:** Citra (Image Data)
- **Jumlah Kelas (3 Kelas Target):**
  1. `[Nama Kelas 1]`
  2. `[Nama Kelas 2]`
  3. `[Nama Kelas 3]`
- **Total Data:** `[Isi jumlah total citra, misal: 5.000 gambar (asli + augmentasi dengan rasio maksimal 1:4)]`
- **Tahapan Pra-pemrosesan:**
  - Penyesuaian ukuran citra (*resizing*) sesuai kebutuhan input masing-masing model (`224x224` untuk ResNet50 dan `[299x299 / 224x224]` untuk InceptionV3).
  - Normalisasi / *preprocessing* bawaan arsitektur model.
  - Augmentasi data untuk meningkatkan variasi data latih dan mencegah *overfitting*.

---

## 📁 Struktur Repositori

```text
ArchiScan-Nusantara-Web/
├── .gitattributes
├── .gitignore
├── app.py                      # File utama aplikasi web Streamlit
├── model_inceptionv3.keras     # Model hasil pelatihan arsitektur InceptionV3
├── model_resnet50.keras        # Model hasil pelatihan arsitektur ResNet50
├── README.md                   # Dokumentasi proyek
└── requirements.txt            # Daftar dependensi library Python
