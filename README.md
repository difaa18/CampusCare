# 🎓 CampusCare
### Student Academic Performance Prediction

CampusCare merupakan aplikasi berbasis web yang dikembangkan sebagai proyek Capstone Celerates Data Science & Generative AI Bootcamp. Aplikasi ini bertujuan untuk mengeksplorasi dan memvisualisasikan data akademik mahasiswa serta melakukan simulasi klasifikasi status studi berdasarkan data akademik yang tersedia hingga akhir semester pertama.

CampusCare menggunakan pendekatan *Machine Learning* untuk mengklasifikasikan kemungkinan status studi mahasiswa ke dalam tiga kategori, yaitu **Dropout, Enrolled, dan Graduate**.

Aplikasi ini merupakan prototipe edukasi dan demonstrasi analisis data, bukan sistem pengambilan keputusan akademik yang digunakan secara nyata.

---

## 📌 Daftar Isi

1. [Tentang Project](#-tentang-project)
2. [Tujuan Project](#-tujuan-project)
3. [Fitur Aplikasi](#-fitur-aplikasi)
4. [Teknologi yang Digunakan](#-teknologi-yang-digunakan)
5. [Dataset](#-dataset)
6. [Struktur Project](#-struktur-project)
7. [Persyaratan Sistem](#-persyaratan-sistem)
8. [Instalasi dan Konfigurasi](#-instalasi-dan-konfigurasi)
9. [Menjalankan Aplikasi](#-menjalankan-aplikasi)
10. [Alur Penggunaan](#-alur-penggunaan)
11. [Metodologi Machine Learning](#-metodologi-machine-learning)
12. [Output Model](#-output-model)
13. [Batasan Project](#-batasan-project)
14. [Tim Pengembang](#-tim-pengembang)
15. [Referensi](#-referensi)

---

## 📖 Tentang Project

CampusCare dikembangkan sebagai prototipe aplikasi analisis akademik mahasiswa yang menggabungkan konsep Data Science, Machine Learning, dan visualisasi data.

Permasalahan yang diangkat adalah bagaimana data akademik mahasiswa dapat dimanfaatkan untuk memahami pola keberhasilan studi dan melakukan simulasi klasifikasi status studi.

Melalui aplikasi ini, pengguna dapat mengeksplorasi dataset, melihat ringkasan informasi akademik, memahami hasil evaluasi model Machine Learning, serta mencoba simulasi prediksi berdasarkan profil akademik mahasiswa.

CampusCare menggunakan dataset publik dari UCI Machine Learning Repository. Dataset tersebut berasal dari institusi pendidikan di Portugal dan bukan merupakan data mahasiswa Universitas Negeri Surabaya (UNESA).

## 🎯 Tujuan Project

- Mengimplementasikan proses pengolahan dan analisis data akademik.
- Mengeksplorasi karakteristik dan distribusi data mahasiswa.
- Membangun model klasifikasi untuk mengelompokkan status studi mahasiswa.
- Menampilkan hasil evaluasi model melalui visualisasi yang mudah dipahami.
- Menyediakan simulasi prediksi berbasis profil akademik mahasiswa.
- Mengembangkan prototipe aplikasi Data Science menggunakan Streamlit.

---

## ✨ Fitur Aplikasi

CampusCare memiliki lima halaman utama dengan fungsi yang berbeda.

### 1. 🏠 Beranda

Halaman utama yang memberikan gambaran umum mengenai CampusCare.

Informasi yang ditampilkan meliputi:
- Pengenalan dan tujuan aplikasi.
- Ringkasan dataset yang digunakan.
- Gambaran umum klasifikasi status studi.
- Informasi singkat mengenai kategori status mahasiswa.

### 2. 📊 Eksplorasi Data

Halaman untuk memahami karakteristik dataset sebelum dilakukan pemodelan Machine Learning.

Fitur yang tersedia meliputi:
- Menampilkan data akademik mahasiswa.
- Melihat ringkasan informasi dataset.
- Mengeksplorasi distribusi status studi.
- Menampilkan statistik deskriptif.
- Melihat visualisasi dan pola data akademik.

### 3. 📈 Evaluasi Model

Halaman untuk melihat dan memahami performa model Machine Learning yang telah dilatih.

Informasi yang disajikan meliputi:
- Perbandingan performa model.
- Hasil evaluasi klasifikasi.
- Confusion matrix.
- Informasi metrik evaluasi.
- Visualisasi feature importance.

Halaman ini akan menampilkan hasil evaluasi setelah proses training model selesai dan file output tersedia.

### 4. 🔍 Simulasi Prediksi

Halaman untuk mencoba simulasi klasifikasi status studi berdasarkan input profil akademik mahasiswa.

Pengguna dapat memasukkan informasi akademik yang tersedia hingga akhir semester pertama untuk memperoleh hasil klasifikasi dari model yang telah dilatih.

Kategori hasil klasifikasi:
- **Dropout:** mahasiswa termasuk dalam kategori putus studi pada data target.
- **Enrolled:** mahasiswa termasuk dalam kategori masih terdaftar.
- **Graduate:** mahasiswa termasuk dalam kategori berhasil menyelesaikan studi.

Fitur simulasi memerlukan model Machine Learning yang sudah dilatih dan tersedia di folder `outputs/`.

### 5. ℹ️ Tentang

Halaman yang berisi informasi mengenai identitas, tujuan, teknologi, sumber dataset, dan keterbatasan CampusCare.

---

## 🛠️ Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| Streamlit | Framework pengembangan aplikasi web |
| Pandas | Pengolahan dan manipulasi data |
| NumPy | Operasi numerik |
| Scikit-learn | Pengembangan dan evaluasi model Machine Learning |
| Matplotlib | Visualisasi data |
| Seaborn | Visualisasi statistik |
| Joblib | Penyimpanan dan pemuatan model |
| Jupyter Notebook | Eksplorasi dan eksperimen data |
| Git & GitHub | Version control dan kolaborasi project |

---

## 📂 Dataset

CampusCare menggunakan dataset:

**Predict Students' Dropout and Academic Success**

Sumber dataset: UCI Machine Learning Repository.

Informasi dataset:
- Jumlah data: 4.424 baris.
- Jumlah fitur: 36 fitur.
- Target klasifikasi: Dropout, Enrolled, dan Graduate.
- Sumber data: Institusi pendidikan di Portugal.
- Lisensi: CC BY 4.0.

Dataset digunakan untuk keperluan edukasi, eksplorasi data, dan pengembangan model klasifikasi.

**Sumber dataset:**

https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

---

## 📁 Struktur Project

Berikut struktur direktori utama CampusCare:

```text
CampusCare/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── data.csv
│   └── README.txt
│
├── outputs/
│   └── README.txt
│
├── app.py
├── train.py
├── CampusCare.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

**Penjelasan file dan folder:**

| File/Folder | Fungsi |
|---|---|
| `.streamlit/` | Konfigurasi tampilan aplikasi Streamlit |
| `data/` | Menyimpan dataset yang digunakan |
| `outputs/` | Menyimpan hasil training dan model Machine Learning |
| `app.py` | File utama untuk menjalankan aplikasi CampusCare |
| `train.py` | Proses preprocessing, training, dan evaluasi model |
| `CampusCare.ipynb` | Notebook untuk eksplorasi dan eksperimen data |
| `requirements.txt` | Daftar library Python yang dibutuhkan |
| `README.md` | Dokumentasi project |
| `.gitignore` | Mengatur file yang tidak disertakan dalam Git |

---

## 💻 Persyaratan Sistem

Sebelum menjalankan CampusCare, pastikan perangkat telah memiliki:

- Python versi 3.11 atau 3.12.
- Git.
- Visual Studio Code atau editor kode lainnya.
- Koneksi internet untuk instalasi library dan pengambilan dataset jika diperlukan.

---

## ⚙️ Instalasi dan Konfigurasi

Ikuti langkah berikut untuk menjalankan CampusCare di perangkat lokal.

### 1. Clone Repository

Buka terminal dan jalankan:

```bash
git clone https://github.com/difaa18/CampusCare.git
```

Masuk ke direktori project:

```bash
cd CampusCare
```

### 2. Membuat Virtual Environment

Buat lingkungan Python terpisah untuk project:

```bash
python -m venv .venv
```

Aktifkan virtual environment.

**Windows PowerShell:**

```bash
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 3. Instalasi Library

Instal seluruh library yang dibutuhkan:

```bash
python -m pip install -r requirements.txt
```

### 4. Menyiapkan Dataset

Pastikan dataset tersedia di:

```text
data/data.csv
```

Jika file belum tersedia, unduh dataset resmi dari UCI Machine Learning Repository dan letakkan file CSV di dalam folder `data/`.

Script training juga memiliki mekanisme untuk mencoba mengambil dataset resmi secara otomatis apabila file lokal belum tersedia dan koneksi internet memungkinkan.

---

## 🚀 Menjalankan Aplikasi

Setelah instalasi selesai, aplikasi dapat dijalankan menggunakan perintah:

```bash
python -m streamlit run app.py
```

Setelah berhasil dijalankan, Streamlit akan menampilkan alamat aplikasi di terminal.

Biasanya alamat lokalnya adalah:

```text
http://localhost:8501
```

Buka alamat tersebut melalui browser untuk mengakses CampusCare.

Untuk menghentikan aplikasi, tekan:

```text
Ctrl + C
```

pada terminal yang menjalankan Streamlit.

---

## 🧭 Alur Penggunaan Aplikasi

Berikut alur penggunaan CampusCare:

1. Jalankan aplikasi menggunakan Streamlit.
2. Buka halaman **Beranda** untuk memahami tujuan dan gambaran umum aplikasi.
3. Masuk ke **Eksplorasi Data** untuk melihat dataset, statistik deskriptif, dan visualisasi data akademik.
4. Buka **Evaluasi Model** untuk memahami hasil pengujian performa model setelah training tersedia.
5. Gunakan **Simulasi Prediksi** untuk mencoba klasifikasi berdasarkan profil akademik yang dimasukkan.
6. Kunjungi halaman **Tentang** untuk mengetahui informasi lebih lanjut mengenai project.

**Catatan:** Halaman Evaluasi Model dan Simulasi Prediksi memerlukan hasil training. Jika model belum tersedia, aplikasi akan menampilkan informasi bahwa fitur tersebut belum dapat digunakan.

---

## 🤖 Metodologi Machine Learning

CampusCare menggunakan pendekatan klasifikasi dengan tahapan berikut:

1. **Data Preparation:** mempersiapkan data dan memilih delapan fitur akademik yang tersedia hingga akhir semester pertama.
2. **Preprocessing:** melakukan imputasi nilai dan scaling menggunakan pipeline.
3. **Data Splitting:** membagi dataset menjadi data training sebesar 80% dan data testing sebesar 20% dengan stratifikasi serta random seed 42.
4. **Model Training:** membangun lima model klasifikasi dan membandingkannya dengan baseline mayoritas.
5. **Model Selection:** memilih model berdasarkan nilai macro-F1 melalui 5-fold cross-validation pada data training.
6. **Model Evaluation:** mengevaluasi model terpilih menggunakan data testing yang tidak digunakan dalam proses pemilihan model.
7. **Model Saving:** menyimpan model dan hasil evaluasi ke dalam folder `outputs/`.

Hasil evaluasi yang digunakan mencakup metrik klasifikasi, confusion matrix, dan feature importance.

---

## 📦 Output Model

Hasil proses training disimpan di folder `outputs/`.

Output yang diharapkan mencakup:
- `model.joblib` — model Machine Learning yang telah dilatih.
- File metrik evaluasi dalam format CSV atau JSON.
- Confusion matrix.
- Feature importance.
- Informasi pendukung hasil evaluasi lainnya.

Untuk menghasilkan output tersebut, jalankan:

```bash
python train.py
```

Setelah proses training berhasil, pastikan file yang dihasilkan tersedia sebelum menggunakan fitur Evaluasi Model dan Simulasi Prediksi.

---

## ⚠️ Batasan Project

CampusCare memiliki beberapa keterbatasan yang perlu diperhatikan:

- Dataset berasal dari Portugal, bukan dari UNESA atau perguruan tinggi Indonesia.
- Hasil klasifikasi merupakan simulasi edukasi dan tidak dapat dijadikan dasar keputusan akademik nyata.
- Data yang digunakan terbatas pada fitur akademik yang tersedia hingga akhir semester pertama.
- Dataset tidak menyediakan informasi tahun yang dapat digunakan untuk pemisahan berdasarkan waktu.
- Validasi terhadap kondisi pendidikan lokal belum dilakukan.
- Pengujian fairness atau keadilan model belum dilakukan.
- Hasil prediksi bergantung pada kualitas data dan performa model yang dihasilkan.

Pengguna disarankan menggunakan profil fiktif untuk mencoba fitur simulasi dan tidak memasukkan data pribadi mahasiswa.

---

## 👥 Tim Pengembang

CampusCare dikembangkan oleh **Kelompok 1** sebagai proyek Capstone dalam program **Celerates Data Science & Generative AI Bootcamp**.

Berikut merupakan anggota tim pengembang CampusCare:

| No. | Nama Anggota | NIM |
|---|---|---|
| 1 | Agia Nariswari Wardhana | 24051214013 |
| 2 | Maria Elvaretta Cempaka Ayu S. | 24051214033 |
| 3 | Devan Ra'Afi Firmansyah | 24051214044 |
| 4 | Muhammad Difaa Ihlasulamal M. | 24051214178 |
| 5 | Rabban Reksa Restungkara | 24051214078 |

Project ini dikembangkan melalui kolaborasi tim yang mencakup pengembangan aplikasi, pengolahan data, dan pengembangan model Machine Learning.

---

## 📚 Referensi

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository.

https://doi.org/10.24432/C5MC89

Lisensi dataset: Creative Commons Attribution 4.0 International (CC BY 4.0).

---

**CampusCare — Understanding Academic Data, Supporting Better Insights.**