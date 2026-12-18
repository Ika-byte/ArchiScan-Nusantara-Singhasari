import keras
import numpy as np
from keras.preprocessing import image
from keras.applications.resnet50 import preprocess_input

# 1. Load model yang sudah disimpan
# Ganti 'model_anda.keras' dengan nama file model Anda
model = keras.models.load_model('model_anda.keras')

# 2. Daftar path gambar uji yang ingin diprediksi
img_paths = [
    'gambar_1.jpg',
    'gambar_2.jpg',
    'gambar_3.jpg',
]

# 3. Label kelas (sesuaikan dengan urutan saat training)
class_names = ['Kelas_0', 'Kelas_1', 'Kelas_2']

# 4. Proses prediksi untuk setiap gambar
for img_path in img_paths:
  # Resize gambar ke 224x224 sesuai input layer ResNet50
  img = image.load_img(img_path, target_size=(224, 224))
  img_array = image.img_to_array(img)
  img_array = np.expand_dims(img_array, axis=0)

  # Lakukan preprocessing (jangan lupa jika di dalam model sudah ada layer add/BGR,
  # pastikan tidak terjadi double preprocessing)
  # img_array = preprocess_input(img_array) # <-- Hapus komentar jika diperlukan

  # Prediksi
  predictions = model.predict(img_array)
  predicted_class = np.argmax(predictions[0])
  confidence = np.max(predictions[0]) * 100

  print(
      f'Gambar: {img_path} -> Prediksi: {class_names[predicted_class]}'
      f' ({confidence:.2f}%)'
  )
