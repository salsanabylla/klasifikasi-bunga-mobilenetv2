# Klasifikasi Citra Bunga Menggunakan MobileNetV2

## Deskripsi

Project ini merupakan implementasi evaluasi model klasifikasi citra bunga menggunakan **Convolutional Neural Network (CNN)** dengan arsitektur **MobileNetV2** dan pendekatan **Transfer Learning**.

Model digunakan untuk mengklasifikasikan gambar ke dalam lima kategori bunga, yaitu:

1. Daisy
2. Dandelion
3. Roses
4. Sunflowers
5. Tulips

Program dibuat menggunakan bahasa pemrograman Python dan dijalankan melalui Visual Studio Code (VS Code).

## Tujuan

Project ini bertujuan untuk:
- Membangun model klasifikasi citra bunga menggunakan MobileNetV2.
- Melakukan pembagian dataset menjadi data training, validation, dan testing.
- Melatih model menggunakan pendekatan Transfer Learning.
- Mengukur performa model menggunakan accuracy, precision, recall, dan F1-score.
- Menampilkan confusion matrix untuk mengetahui kesalahan klasifikasi.
- Mengidentifikasi dua kelas bunga yang paling sering tertukar.
- Menampilkan gambar yang salah diprediksi oleh model.

## Dataset

Dataset yang digunakan adalah **Flower Photos** dari TensorFlow.

Dataset terdiri atas lima kelas bunga. Setiap kelas diambil sebanyak maksimal 100 gambar sehingga total dataset yang digunakan adalah 500 gambar.

Dataset dibagi menggunakan perbandingan 60:20:20 pada setiap kelas.

| Kelas | Training | Validation | Testing |
|---|---:|---:|---:|
| Daisy | 60 | 20 | 20 |
| Dandelion | 60 | 20 | 20 |
| Roses | 60 | 20 | 20 |
| Sunflowers | 60 | 20 | 20 |
| Tulips | 60 | 20 | 20 |
| **Total** | **300** | **100** | **100** |

Pembagian dilakukan agar tidak terdapat gambar yang sama pada data training, validation, dan testing.

Sumber dataset:

https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz

## Teknologi dan Library

Project ini menggunakan:
- Python
- TensorFlow
- Keras
- MobileNetV2
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow

## Arsitektur Model

Model menggunakan MobileNetV2 dengan pretrained weights dari ImageNet.

Konfigurasi model:
- Image size: 224 × 224 piksel
- Batch size: 16
- Maksimal epoch: 20
- Optimizer: Adam
- Loss function: Categorical Crossentropy
- Dropout: 0,3
- EarlyStopping: patience = 5

Arsitektur classification head terdiri atas:
1. GlobalAveragePooling2D
2. Dropout
3. Dense layer dengan 128 neuron dan aktivasi ReLU
4. Output layer dengan 5 neuron dan aktivasi Softmax

MobileNetV2 digunakan sebagai feature extractor dengan bobot pretrained yang dibekukan selama proses training.

## Hasil Evaluasi

Berdasarkan pengujian terhadap 100 gambar testing, diperoleh hasil sebagai berikut:

| Metrik | Hasil |
|---|---:|
| Total data testing | 100 |
| Prediksi benar | 73 |
| Prediksi salah | 27 |
| Accuracy | 73,00% |
| Macro Precision | 0,7387 |
| Macro Recall | 0,7300 |
| Macro F1-score | 0,7307 |
| Weighted F1-score | 0,7307 |

### Classification Report

| Kelas | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Daisy | 0,8125 | 0,6500 | 0,7222 |
| Dandelion | 0,8333 | 0,7500 | 0,7895 |
| Roses | 0,6957 | 0,8000 | 0,7442 |
| Sunflowers | 0,6522 | 0,7500 | 0,6977 |
| Tulips | 0,7000 | 0,7000 | 0,7000 |

### Analisis Kesalahan Klasifikasi

Dua kelas yang paling sering tertukar adalah Roses dan Tulips.

- Roses diprediksi sebagai Tulips: 3 gambar.
- Tulips diprediksi sebagai Roses: 4 gambar.
- Total kesalahan dua arah: 7 gambar.

Hasil tersebut menunjukkan bahwa model masih mengalami kesulitan dalam membedakan beberapa karakteristik visual antara kedua kelas bunga tersebut.

Secara keseluruhan, model memperoleh accuracy sebesar 73% dan menunjukkan performa klasifikasi yang cukup, tetapi masih memiliki ruang untuk perbaikan.

## Instalasi dan Cara Menjalankan

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/klasifikasi-bunga-mobilenetv2.git
```

Ganti `USERNAME` dengan username GitHub pemilik repository.

### 2. Masuk ke Folder Project

```bash
cd klasifikasi-bunga-mobilenetv2
```

### 3. Buat Virtual Environment

```bash
python -m venv venv
```

Aktifkan virtual environment pada Windows:

```bash
venv\Scripts\activate
```

### 4. Install Library

```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn pillow
```

### 5. Siapkan Dataset

Unduh dataset Flower Photos dari tautan berikut:

https://storage.googleapis.com/download.tensorflow.org/download.tensorflow.org/example_images/flower_photos.tgz

Ekstrak dataset dan letakkan folder `flower_photos` sesuai lokasi dataset yang digunakan pada konfigurasi program.

### 6. Jalankan Program

```bash
python evaluasi_bunga.py
```

Program akan menjalankan proses persiapan dataset, training model, dan evaluasi sesuai konfigurasi pada source code.

**Catatan:** Jika ingin menjalankan evaluasi menggunakan model yang sudah dilatih, pastikan file `mobilenetv2_bunga.keras` tersedia dan ikuti alur pemuatan model yang terdapat pada source code.