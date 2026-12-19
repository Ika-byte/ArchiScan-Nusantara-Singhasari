Tentu! Contoh `README.md` yang Anda berikan itu sangat lengkap dan terstruktur rapi (bahkan itu adalah contoh repositori asli milik salah satu asisten lab di modul Anda!).

Berikut adalah **`README.md` versi ArchiScan Nusantara** yang sudah saya rombak total mengikuti gaya, struktur, tabel metrik, diagram alur arsitektur, hingga *Quick Stats* persis seperti contoh tersebut—namun **100% disesuaikan dengan proyek Anda** (`model_resnet50.keras`, `model_inceptionv3.keras`, `app.py`, dan link Streamlit Anda).

Anda tinggal **Copy–Paste** seluruh kode Markdown di bawah ini ke dalam file `README.md` Anda di VS Code, lalu ganti bagian dalam tanda kurung siku `[...]` dengan angka asli hasil training Anda.

```markdown
# 🏛️ ArchiScan Nusantara
### Deep Learning-Based Indonesian Traditional Architecture Classification

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://archiscan-nusantara.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Deep%20Learning-orange.svg)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red.svg)

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Error Analysis](#-error-analysis)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Contributors](#-contributors)

---

## 🎯 Overview
**ArchiScan Nusantara** is a comprehensive image classification system using deep learning techniques to identify and classify Indonesian traditional/heritage architecture into three primary classes: **`[Kelas 1]`**, **`[Kelas 2]`**, and **`[Kelas 3]`**. The system compares two *Transfer Learning* Convolutional Neural Network (CNN) architectures—**ResNet50** and **InceptionV3**—to determine the most effective model for architectural recognition.

### 🎓 Academic Context
- **Course:** Machine Learning (Final Exam / UAP)
- **Institution:** University of Muhammadiyah Malang (UMM)
- **Laboratory:** Informatics Laboratory, 2026

### 🌟 Project Highlights
- ✅ Two state-of-the-art deep learning models (**ResNet50** & **InceptionV3**)
- ✅ Comprehensive error analysis, confusion matrix & confidence evaluation
- ✅ Interactive, responsive web-based interface built with **Streamlit**
- ✅ Real-time single image prediction with probability breakdown
- ✅ Deployed publicly via **Streamlit Community Cloud**

---

## 📊 Dataset

### Dataset Information
- **Source:** `[Nama Sumber, misal: Kaggle / Roboflow — cantumkan tautannya]`
- **Total Images:** `[Jumlah Total, misal: 5.000 images]` *(Original + Augmented, max ratio 1:4)*
- **Classes:** 3 architectural classes (`[Kelas 1]`, `[Kelas 2]`, `[Kelas 3]`)
- **Image Format:** RGB Images (`.jpg`, `.jpeg`, `.png`)
- **Image Size:** Resized to `224x224` (ResNet50) and `[299x299 / 224x224]` (InceptionV3)

### Class Distribution
| Class | Training Samples | Validation Samples | Test Samples | Total |
| :--- | :---: | :---: | :---: | :---: |
| **`[Kelas 1]`** | `[XXX]` | `[XXX]` | `[XXX]` | `[XXX]` |
| **`[Kelas 2]`** | `[XXX]` | `[XXX]` | `[XXX]` | `[XXX]` |
| **`[Kelas 3]`** | `[XXX]` | `[XXX]` | `[XXX]` | `[XXX]` |
| **Total** | **`[XXXX]`** | **`[XXXX]`** | **`[XXXX]`** | **`[XXXX]`** |

### 📈 Data Distribution Visualization
```text
[Kelas 1] (XX.X%)  ████████████████████████
[Kelas 2] (XX.X%)  ████████████████████████
[Kelas 3] (XX.X%)  ████████████████████████

```

### ⚖️ Preprocessing & Data Augmentation

To improve model generalization and prevent overfitting, we implemented:

* **Resizing & Normalization:** Model-specific preprocessing (`preprocess_input` embedded inside the Keras model architecture).
* **Data Augmentation:** Rotation, horizontal flip, zoom, and brightness adjustments (maximum augmentation ratio strictly kept within **1:4**).

---

## 🏗️ Models Architecture

### 1️⃣ ResNet50 (Residual Network)

**Architecture Overview:**

```text
Input (224x224x3)
    ↓
ResNet50 Preprocessing (RGB → BGR & Mean Subtraction)
    ↓
ResNet50 Base (ImageNet Pretrained)
    ↓
GlobalAveragePooling2D
    ↓
Dense / Dropout Layers (Classification Head)
    ↓
Dense(3, softmax)

```

* **Transfer Learning Strategy:** Fine-tuning pretrained ImageNet weights for 3 architectural target classes.
* **Key Advantages:** Residual skip connections solve vanishing gradient problems in deep networks.

### 2️⃣ InceptionV3

**Architecture Overview:**

```text
Input (299x299x3 / 224x224x3)
    ↓
InceptionV3 Preprocessing
    ↓
InceptionV3 Base (ImageNet Pretrained)
    ↓
GlobalAveragePooling2D
    ↓
Dense / Dropout Layers (Classification Head)
    ↓
Dense(3, softmax)

```

* **Transfer Learning Strategy:** Fine-tuning multi-scale Inception modules to capture both fine textures and broad structural shapes.
* **Key Advantages:** Parallel convolutional filters of different sizes capture architectural details efficiently.

---

## 📊 Performance Comparison

### 🏆 Overall Accuracy Comparison

| Model | Accuracy | Precision | Recall | F1-Score | File |
| --- | --- | --- | --- | --- | --- |
| **ResNet50** | `[XX.X%]` | `[0.XX]` | `[0.XX]` | `[0.XX]` | `model_resnet50.keras` |
| **InceptionV3** | `[XX.X%]` | `[0.XX]` | `[0.XX]` | `[0.XX]` | `model_inceptionv3.keras` |

### 📈 Performance Visualization

```text
Overall Accuracy
ResNet50      ████████████████████████████████████  [XX.X%]
InceptionV3   █████████████████████████████████     [XX.X%]

```

### 🎯 Detailed Per-Class Performance

#### 1. `[Kelas 1]`

| Model | Precision | Recall | F1-Score |
| --- | --- | --- | --- |
| **ResNet50** | `[0.XX]` | `[0.XX]` | `[0.XX]` |
| **InceptionV3** | `[0.XX]` | `[0.XX]` | `[0.XX]` |

#### 2. `[Kelas 2]`

| Model | Precision | Recall | F1-Score |
| --- | --- | --- | --- |
| **ResNet50** | `[0.XX]` | `[0.XX]` | `[0.XX]` |
| **InceptionV3** | `[0.XX]` | `[0.XX]` | `[0.XX]` |

#### 3. `[Kelas 3]`

| Model | Precision | Recall | F1-Score |
| --- | --- | --- | --- |
| **ResNet50** | `[0.XX]` | `[0.XX]` | `[0.XX]` |
| **InceptionV3** | `[0.XX]` | `[0.XX]` | `[0.XX]` |

---

## 🔍 Error Analysis

### Best Model Analysis (`[ResNet50 / InceptionV3]`)

* **Confusion Matrix & Training Curves:** *(Anda bisa menaruh file gambar grafik di folder `assets/` lalu menampilkannya di sini)*
```markdown
![Accuracy and Loss](assets/accuracy_loss.png)
![Confusion Matrix](assets/confusion_matrix.png)

```


* **Key Insights:**
1. Model **`[ResNet50 / InceptionV3]`** achieved the highest overall accuracy (`[XX.X%]`) and F1-Score (`[0.XX]`).
2. Most common misclassification occurs between **`[Kelas A]`** and **`[Kelas B]`**, likely due to similar roof shapes, textures, or lighting conditions.



---

## 🎨 Key Features

* **🖼️ Single Image Prediction:** Upload any architectural image (`.jpg`, `.jpeg`, `.png`) and receive instant classification with confidence scores.
* **🔄 Multi-Model Switching:** Compare predictions directly between **ResNet50** and **InceptionV3**.
* **📊 Interactive Metrics & Visualization:** Clean, responsive web dashboard displaying class probabilities and model evaluation summaries.
* **☁️ Ready-to-Use Live Demo:** Accessible anywhere via Streamlit Community Cloud without local setup.

---

## 🚀 Installation

### Prerequisites

* Python 3.10 or higher
* `pip` package manager

### Step 1: Clone Repository

```bash
git clone [https://github.com/](https://github.com/)[username]/[nama-repo].git
cd ArchiScan-Nusantara-Web

```

### Step 2: Create Virtual Environment (Optional)

```bash
python -m venv venv

```

Activate it:

* **Windows:** `venv\Scripts\activate`
* **macOS / Linux:** `source venv/bin/activate`

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt

```

---

## 💻 Usage

### Running Locally

Run the Streamlit web application from the project root directory:

```bash
streamlit run app.py

```

The application will automatically open in your browser at:

```text
http://localhost:8501

```

### Example Python Inference

```python
import keras
import numpy as np
from keras.preprocessing import image

# Load trained model
model = keras.models.load_model('model_resnet50.keras')

# Class names (match training folder order)
class_names = ['Kelas_1', 'Kelas_2', 'Kelas_3']

# Load and resize image
img = image.load_img('path/to/image.jpg', target_size=(224, 224))
img_array = np.expand_dims(image.img_to_array(img), axis=0)

# Predict
predictions = model.predict(img_array)
predicted_class = class_names[np.argmax(predictions[0])]
confidence = np.max(predictions[0]) * 100

print(f'Prediction: {predicted_class} ({confidence:.2f}%)')

```

---

## 🌐 Live Demo

🎉 **Try it Now!**

Access the deployed web application directly at:

👉 **[https://archiscan-nusantara.streamlit.app/](https://archiscan-nusantara.streamlit.app/)**

---

## 📁 Project Structure

```text
ArchiScan-Nusantara-Web/
├── .gitattributes
├── .gitignore
├── app.py                      # Main Streamlit web application
├── model_inceptionv3.keras     # Trained InceptionV3 model
├── model_resnet50.keras        # Trained ResNet50 model
├── README.md                   # Project documentation
└── requirements.txt            # Python dependencies

```

---

## 🛠️ Technologies Used

* **Deep Learning:** TensorFlow, Keras
* **Web Framework:** Streamlit
* **Data Processing & Math:** NumPy, Pillow, Pandas
* **Visualization:** Matplotlib

---

## 👥 Contributors

* **`[Nama Lengkap Anda]`** (`[NIM]`) — *Lead Developer & ML Engineer*
* **`[Nama Anggota Lain]`** (`[NIM]`) — *(Hapus jika dikerjakan individu)*

---

## 📊 Quick Stats

| Metric | Value |
| --- | --- |
| 🎯 **Best Accuracy** | `[XX.X%]` (`[ResNet50 / InceptionV3]`) |
| 📦 **Models Trained** | 2 (ResNet50 & InceptionV3) |
| 🏛️ **Classes Detected** | 3 |
| 🏆 **Best F1-Score** | `[0.XX]` |
| 🌐 **Deployment** | Streamlit Community Cloud |

---

*Made with ❤️ for Machine Learning Final Exam (UAP) — Universitas Muhammadiyah Malang (2026)*

```

### Cara Mengisi & Menyelesaikan:
1. Ganti semua teks di dalam tanda **`[...]`** dengan data asli Anda (nama 3 kelas, jumlah gambar, metrik akurasi/F1-score dari kedua model, username GitHub, serta Nama & NIM).
2. Jika Anda ingin menampilkan gambar grafik (*Confusion Matrix* / *Accuracy & Loss*) langsung di dalam README seperti contoh di atas, buat folder baru bernama **`assets`** di dalam `ArchiScan-Nusantara-Web`, masukkan file gambar `.png` Anda ke sana, lalu hapus tanda komentar pada bagian `![Accuracy and Loss](assets/...)`.
3. Tekan **`Ctrl + S`** untuk menyimpan, lalu **`Ctrl + Shift + V`** di VS Code untuk melihat pratinjau hasilnya. Setelah itu tinggal `git add .`, `git commit -m "Update README"`, dan `git push`.

```
