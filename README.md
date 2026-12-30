# Numera - Pengenalan Simbol Matematika Tulisan Tangan

**Numera** adalah aplikasi berbasis web untuk mengenali simbol matematika yang ditulis tangan menggunakan teknologi *deep learning*. Pengguna dapat menggambar simbol pada kanvas atau mengunggah gambar, kemudian sistem akan memprediksi simbol tersebut menggunakan model klasifikasi gambar.

Proyek ini membandingkan dua arsitektur, yaitu **Custom Convolutional Neural Network (CNN)** dan **MobileNetV2**, serta menyediakan fitur belajar simbol, kuis, dan analisis performa model.

---

## Daftar Isi

- [Gambaran Umum](#-gambaran-umum)
- [Fitur Aplikasi](#-fitur-aplikasi)
- [Dataset](#-dataset)
- [Pra-pemrosesan Data](#-pra-pemrosesan-data)
- [Model Deep Learning](#-model-deep-learning)
- [Hasil Evaluasi](#-hasil-evaluasi)
- [Struktur Proyek](#-struktur-proyek)
- [Teknologi yang Digunakan](#-teknologi-yang-digunakan)
- [Persiapan dan Instalasi](#-persiapan-dan-instalasi)
- [Menjalankan Aplikasi](#-menjalankan-aplikasi)
- [Alur Notebook](#-alur-notebook)
- [Catatan Penggunaan](#-catatan-penggunaan)
- [Repository Proyek](#-repository-proyek)
- [Tautan Demo Langsung](#-tautan-demo-langsung)
---

## 🎯 Gambaran Umum

Numera dikembangkan untuk mengenali **19 kelas simbol matematika** dari gambar tulisan tangan. Kelas tersebut terdiri atas:

- **Digit:** 0 sampai 9.
- **Operator dan simbol matematika:** penjumlahan (`+`), desimal (`.`), pembagian (`÷`), sama dengan (`=`), perkalian (`×`), dan pengurangan (`−`).
- **Variabel:** `x`, `y`, dan `z`.

Aplikasi menyediakan dua pilihan model agar pengguna dapat mencoba dan membandingkan hasil prediksi dari masing-masing model. Numera juga dilengkapi halaman pembelajaran simbol dan kuis sederhana untuk latihan pengenalan angka.

### Ringkasan Proyek

| Informasi | Keterangan |
|---|---|
| Nama proyek | Numera |
| Jenis proyek | Klasifikasi gambar |
| Bidang | Machine Learning / Deep Learning |
| Objek pengenalan | Simbol matematika tulisan tangan |
| Jumlah kelas | 19 |
| Jumlah gambar yang digunakan | 10.071 |
| Model | Custom CNN dan MobileNetV2 |
| Ukuran input model | 128 × 128 piksel |
| Antarmuka aplikasi | Streamlit |
| Repository GitHub | [nurhidayahdzakirah/numera](https://github.com/nurhidayahdzakirah/numera) |

---

## ✨ Fitur Aplikasi

Aplikasi Numera memiliki beberapa halaman utama:

### 1. Home
Halaman awal yang memperkenalkan Numera, menampilkan ringkasan dataset dan model, serta menyediakan akses menuju fitur pengenalan dan kuis.

### 2. AI Recognition
Fitur untuk melakukan prediksi simbol matematika. Pengguna dapat:
- Menggambar simbol secara langsung pada kanvas.
- Mengunggah gambar berformat PNG, JPG, JPEG, atau BMP.
- Memilih model Custom CNN atau MobileNetV2.
- Mengaktifkan opsi *Auto-crop & Center* untuk membantu memotong dan memusatkan area simbol.
- Melihat hasil prediksi beserta nilai keyakinan (*confidence*) untuk beberapa kemungkinan kelas teratas.

### 3. Learn Symbols
Halaman katalog yang menampilkan 19 kelas simbol yang dapat dikenali model, termasuk digit, operator matematika, dan variabel.

### 4. Practice Quiz
Fitur latihan berupa soal aritmatika singkat. Pengguna menuliskan jawaban pada kanvas, kemudian model membaca hasil tulisan tersebut dan sistem membandingkannya dengan jawaban yang diharapkan. Skor dan jumlah percobaan ditampilkan selama sesi kuis.

### 5. Model Analytics
Halaman analisis yang menampilkan perbandingan metrik kedua model, kurva akurasi dan loss, *confusion matrix*, serta contoh hasil prediksi pada data uji.

### 6. About
Halaman yang berisi penjelasan singkat mengenai Numera, cakupan kelas, ukuran input, dan model yang digunakan.

---

## 📊 Dataset

Dataset yang digunakan adalah **Handwritten Math Symbols** dari Kaggle.

- **Sumber:** [Handwritten Math Symbols — Kaggle](https://www.kaggle.com/datasets/sagyamthapa/handwritten-math-symbols)
- **Pemilik/penerbit dataset:** sagyamthapa
- **Jumlah gambar valid yang digunakan:** 10.071
- **Jumlah kelas:** 19
- **Format gambar:** PNG, JPG, JPEG, dan BMP yang dapat dibaca oleh proses pemuatan data.

### Distribusi Data

Dataset dibagi menjadi data latih (*training*), validasi (*validation*), dan pengujian (*testing*) dengan pendekatan pembagian berstrata (*stratified split*) dan rasio sekitar 80:10:10.

| Bagian data | Jumlah gambar | Persentase |
|---|---:|---:|
| Training | 8.056 | 80% |
| Validation | 1.007 | 10% |
| Testing | 1.008 | 10% |
| **Total** | **10.071** | **100%** |

Jumlah gambar pada setiap kelas tidak sama (dataset tidak seimbang). Karena itu, hasil evaluasi juga dilaporkan menggunakan macro precision, macro recall, dan macro F1-score, bukan hanya akurasi. Rincian pembagian setiap gambar disimpan pada `results/split_manifest.csv`.

---

## ⚙️ Pra-pemrosesan Data

Tahap pra-pemrosesan dilakukan sebelum data digunakan untuk melatih dan mengevaluasi model. Secara umum, alurnya adalah:

```text
Dataset Handwritten Math Symbols
              ↓
Pemeriksaan dan penghapusan gambar rusak
              ↓
Identifikasi 19 kelas simbol
              ↓
Pembagian data secara stratified
        (80% / 10% / 10%)
              ↓
Pemuatan dan pengubahan ukuran gambar
          (128 × 128)
              ↓
Penyesuaian nilai piksel sesuai model
              ↓
Training, Validation, dan Testing
```

Beberapa konfigurasi yang digunakan:
- Ukuran gambar masukan: **128 × 128 piksel**.
- Ukuran batch: **32**.
- *Random seed*: **42**.
- Pembagian data menggunakan `train_test_split` dengan stratifikasi dan `random_state=42`.
- Gambar dibaca dalam format tiga kanal warna (RGB) dan diubah ukurannya menjadi 128 × 128 piksel.
- Augmentasi saat pelatihan meliputi rotasi, zoom, dan translasi.
- Pembalikan horizontal maupun vertikal tidak digunakan karena dapat mengubah makna simbol matematika (misalnya bentuk angka 6 dan 9).

---

## 🧠 Model Deep Learning

Dua model digunakan dalam eksperimen ini.

### 1. Custom CNN

Custom CNN merupakan model CNN yang dirancang dan dilatih menggunakan dataset proyek. Model mempelajari fitur visual simbol melalui beberapa lapisan konvolusi.

Komponen utama model:
- Lapisan augmentasi gambar dan normalisasi nilai piksel.
- Tiga blok `Conv2D` dengan 32, 64, dan 128 filter serta aktivasi ReLU.
- `BatchNormalization`, `MaxPooling2D`, dan `Dropout` pada blok konvolusi.
- `GlobalAveragePooling2D`, lapisan Dense 256 unit, dan `Softmax` untuk klasifikasi 19 kelas.

Model dilatih dari awal menggunakan optimizer Adam dengan *learning rate* awal 0,001 dan fungsi loss `sparse_categorical_crossentropy`. Pelatihan maksimal 30 epoch menggunakan `EarlyStopping` dan `ReduceLROnPlateau`.

Model tersimpan pada `models/custom_cnn.keras`.

### 2. MobileNetV2

MobileNetV2 merupakan arsitektur CNN yang telah dilatih sebelumnya (*pretrained*) menggunakan ImageNet dan digunakan melalui pendekatan *transfer learning*. Pada tahap awal, bagian dasar model dibekukan, kemudian ditambahkan lapisan klasifikasi untuk mengenali 19 kelas simbol pada dataset ini.

Komponen utama model:
- Augmentasi gambar dan pra-pemrosesan khusus MobileNetV2.
- *Pretrained backbone* MobileNetV2 dengan bobot ImageNet.
- `GlobalAveragePooling2D`, Dropout, Dense 192 unit, dan Softmax untuk 19 kelas.

Strategi pelatihan menggunakan dua tahap: *feature extraction* dengan backbone dibekukan, kemudian *fine-tuning* pada sebagian lapisan akhir backbone. Optimizer Adam digunakan dengan *learning rate* awal 0,001 dan diturunkan menjadi 0,00001 pada tahap *fine-tuning*.

Model tersimpan pada `models/mobilenetv2.keras`.

---

## 📈 Hasil Evaluasi

Evaluasi dilakukan menggunakan data uji yang sama untuk kedua model. Berikut ringkasan hasil yang tercatat pada `results/model_comparison.csv`.

| Metrik | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Akurasi | 68,45% | **99,21%** |
| Macro Precision | 83,44% | **99,25%** |
| Macro Recall | 70,31% | **99,03%** |
| Macro F1-score | 68,98% | **99,13%** |
| Waktu training (menit) | 3,16 | 6,55 |
| Ukuran model (MB) | **1,59** | 23,59 |
| Rata-rata latensi (ms/gambar) | **1,27** | 2,66 |
| Prediksi benar | 690 | **1.000** |
| Prediksi salah | 318 | **8** |

Berdasarkan hasil evaluasi tersebut, MobileNetV2 memperoleh akurasi dan nilai macro F1-score lebih tinggi pada data uji. Sementara itu, Custom CNN memiliki ukuran file model dan rata-rata latensi yang lebih rendah.

Hasil ini menggambarkan performa pada pembagian dataset yang digunakan dalam eksperimen. Hasil evaluasi tidak otomatis menjamin tingkat akurasi yang sama pada semua tulisan tangan, kondisi gambar, atau pengguna yang belum pernah muncul dalam dataset.

### Visualisasi Hasil

Visualisasi evaluasi tersedia di folder `results/` dan dapat dibuka melalui halaman **Model Analytics** pada aplikasi.

- `curve_custom_cnn.png` — kurva akurasi dan loss Custom CNN.
- `curve_mobilenetv2.png` — kurva akurasi dan loss MobileNetV2.
- `confusion_matrix_custom_cnn.png` — confusion matrix Custom CNN.
- `confusion_matrix_mobilenetv2.png` — confusion matrix MobileNetV2.
- `random_test_predictions.png` — contoh prediksi pada data uji.

---

## 📁 Struktur Proyek

```text
numera-main/
│
├── .devcontainer/
│   └── devcontainer.json
│
├── models/
│   ├── class_names.json
│   ├── custom_cnn.keras
│   └── mobilenetv2.keras
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_cnn.ipynb
│   ├── 04_mobilenetv2.ipynb
│   └── 05_evaluation.ipynb
│
├── results/
│   ├── confusion_matrix_custom_cnn.png
│   ├── confusion_matrix_mobilenetv2.png
│   ├── curve_custom_cnn.png
│   ├── curve_mobilenetv2.png
│   ├── history_custom_cnn.json
│   ├── history_mobilenetv2.json
│   ├── model_comparison.csv
│   ├── random_test_predictions.png
│   └── split_manifest.csv
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🛠️ Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| TensorFlow | Framework deep learning |
| Keras | Pembuatan dan pelatihan model |
| MobileNetV2 | Model pretrained untuk transfer learning |
| NumPy | Pengolahan array dan data numerik |
| Pandas | Pengolahan data tabular dan hasil evaluasi |
| Pillow (PIL) | Membaca dan memproses gambar |
| SciPy | Mendukung segmentasi komponen gambar |
| Scikit-learn | Pembagian data dan metrik evaluasi |
| Matplotlib | Visualisasi hasil eksperimen |
| Streamlit | Pembuatan antarmuka aplikasi |
| Streamlit Drawable Canvas | Fitur menggambar simbol pada kanvas |
| KaggleHub | Mengunduh dataset dari Kaggle |

---

## 🚀 Persiapan dan Instalasi

Pastikan **Python 3.11** sudah terpasang. Clone repository, masuk ke folder proyek, lalu pasang dependensi:

```bash
git clone https://github.com/nurhidayahdzakirah/numera.git
cd numera
python -m pip install -r requirements.txt
```

Pastikan folder `models/` berisi `class_names.json`, `custom_cnn.keras`, dan `mobilenetv2.keras` agar aplikasi dapat digunakan.

---

## 💻 Menjalankan Aplikasi

Setelah dependensi terpasang dan file model tersedia, jalankan perintah berikut dari folder utama proyek:

```bash
python -m streamlit run app.py
```

Streamlit akan menampilkan alamat aplikasi lokal pada terminal. Biasanya aplikasi dapat dibuka melalui:

```text
http://localhost:8501
```

Pilih halaman **AI Recognition** untuk mencoba prediksi simbol, atau buka halaman lain melalui navigasi aplikasi.

---

## 📓 Alur Notebook

Notebook disusun berdasarkan urutan pengerjaan eksperimen:

| Urutan | Notebook | Keterangan |
|---:|---|---|
| 1 | `01_eda.ipynb` | Exploratory Data Analysis untuk memeriksa dataset dan karakteristik data. |
| 2 | `02_preprocessing.ipynb` | Pra-pemrosesan, pembagian data, dan penyimpanan manifest. |
| 3 | `03_cnn.ipynb` | Pembuatan dan pelatihan model Custom CNN. |
| 4 | `04_mobilenetv2.ipynb` | Pelatihan model MobileNetV2 dengan transfer learning. |
| 5 | `05_evaluation.ipynb` | Evaluasi dan perbandingan performa kedua model. |

Notebook dapat dijalankan melalui Google Colab atau lingkungan Jupyter yang telah disiapkan. Notebook mengambil dataset melalui KaggleHub (atau direktori dataset Kaggle jika tersedia). Untuk menjalankan ulang proses pelatihan, pastikan KaggleHub dan pustaka notebook yang digunakan sudah terpasang, dataset dapat diakses, serta berkas model dan hasil keluaran disimpan pada struktur folder yang sesuai. Dataset mentah tidak disertakan di repository ini.

---

## 📝 Catatan Penggunaan

- Aplikasi ini berfokus pada klasifikasi satu simbol atau jawaban tulisan tangan, bukan sistem pembaca ekspresi matematika lengkap.
- Hasil prediksi dipengaruhi oleh bentuk tulisan, kualitas gambar, ukuran simbol, dan latar belakang.
- Fitur kuis menggunakan hasil pembacaan model untuk memeriksa jawaban. Karena itu, kesalahan pengenalan gambar dapat memengaruhi penilaian.
- Model yang sudah tersedia di folder `models/` digunakan oleh aplikasi. Pelatihan ulang tidak diperlukan hanya untuk menjalankan aplikasi.
- Dataset tidak disertakan dalam struktur ZIP proyek ini. Jika ingin mengulang eksperimen dari awal, unduh dataset dari sumber yang dicantumkan pada bagian Dataset dan sesuaikan lingkungan kerja.

---

## 🔗 Repository Proyek

Kode sumber Numera dapat diakses melalui GitHub: [nurhidayahdzakirah/numera](https://github.com/nurhidayahdzakirah/numera).

Repository tersebut berisi berkas aplikasi, model, notebook eksperimen, dan hasil evaluasi yang tersedia pada proyek.

---
## Tautan Demo Langsung:

[https://numera-app.streamlit.app/](https://numera-app.streamlit.app/)
