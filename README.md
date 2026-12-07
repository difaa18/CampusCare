# 🎓 CampusCare

### Student Academic Performance Prediction

CampusCare merupakan aplikasi berbasis web yang dikembangkan sebagai
proyek Capstone Celerates Data Science & Generative AI Bootcamp.
Aplikasi ini bertujuan untuk mengeksplorasi dan memvisualisasikan data
akademik mahasiswa serta melakukan simulasi klasifikasi status studi
berdasarkan data akademik yang tersedia hingga akhir semester pertama.

CampusCare menggunakan pendekatan *Machine Learning* untuk
mengklasifikasikan kemungkinan status studi mahasiswa ke dalam tiga
kategori, yaitu **Dropout, Enrolled, dan Graduate**.

Aplikasi ini merupakan prototipe edukasi dan demonstrasi analisis data,
bukan sistem pengambilan keputusan akademik yang digunakan secara nyata.

------------------------------------------------------------------------

## 📌 Daftar Isi

1.  [Tentang Project](#-tentang-project)
2.  [Tujuan Project](#-tujuan-project)
3.  [Fitur Aplikasi](#-fitur-aplikasi)
4.  [Teknologi yang Digunakan](#-teknologi-yang-digunakan)
5.  [Dataset](#-dataset)
6.  [Struktur Project](#-struktur-project)
7.  [Persyaratan Sistem](#-persyaratan-sistem)
8.  [Instalasi dan Konfigurasi](#-instalasi-dan-konfigurasi)
9.  [Menjalankan Aplikasi](#-menjalankan-aplikasi)
10. [Alur Penggunaan Aplikasi](#-alur-penggunaan-aplikasi)
11. [Integrasi dan Metodologi Machine
    Learning](#-integrasi-dan-metodologi-machine-learning)
12. [Output Model](#-output-model)
13. [Pengujian Aplikasi](#-pengujian-aplikasi)
14. [Batasan Project](#-batasan-project)
15. [Tim Pengembang](#-tim-pengembang)
16. [Referensi](#-referensi)

------------------------------------------------------------------------

## 📖 Tentang Project

CampusCare dikembangkan sebagai prototipe aplikasi analisis akademik
mahasiswa yang menggabungkan konsep Data Science, Machine Learning, dan
visualisasi data.

Permasalahan yang diangkat adalah bagaimana data akademik mahasiswa
dapat dimanfaatkan untuk memahami pola keberhasilan studi dan melakukan
simulasi klasifikasi status studi.

Melalui aplikasi ini, pengguna dapat mengeksplorasi dataset, melihat
ringkasan informasi akademik, memahami hasil evaluasi model Machine
Learning, serta mencoba simulasi prediksi berdasarkan profil akademik
mahasiswa.

CampusCare menggunakan dataset publik dari UCI Machine Learning
Repository. Dataset tersebut berasal dari institusi pendidikan di
Portugal dan bukan merupakan data mahasiswa Universitas Negeri Surabaya
(UNESA).

## 🎯 Tujuan Project

-   Mengimplementasikan proses pengolahan dan analisis data akademik.
-   Mengeksplorasi karakteristik dan distribusi data mahasiswa.
-   Membangun dan mengintegrasikan model klasifikasi untuk
    mengelompokkan status studi mahasiswa.
-   Menampilkan hasil evaluasi model melalui visualisasi yang mudah
    dipahami.
-   Menyediakan simulasi prediksi dan analisis skenario alternatif
    berbasis profil akademik mahasiswa.
-   Mengembangkan prototipe aplikasi Data Science menggunakan Streamlit.

------------------------------------------------------------------------

## ✨ Fitur Aplikasi

CampusCare memiliki lima halaman utama.

### 1. 🏠 Beranda

Halaman utama yang memberikan gambaran umum mengenai CampusCare, tujuan
aplikasi, dataset, dan kategori status studi.

### 2. 📊 Eksplorasi Data

Halaman untuk memahami karakteristik dataset sebelum dan selama proses
pemodelan Machine Learning.

Fitur yang tersedia meliputi: - Menampilkan data akademik mahasiswa. -
Melihat ringkasan informasi dataset. - Mengeksplorasi distribusi status
studi. - Menampilkan statistik deskriptif. - Melihat visualisasi dan
pola data akademik.

### 3. 📈 Evaluasi Model

Halaman untuk melihat dan memahami performa model Machine Learning final
yang telah disiapkan.

Informasi yang disajikan meliputi: - Perbandingan eksperimen model. -
Hasil evaluasi klasifikasi. - Confusion matrix. - Informasi metrik
evaluasi. - Visualisasi feature importance.

### 4. 🔍 Simulasi Prediksi

Halaman untuk mencoba simulasi klasifikasi status studi berdasarkan
input profil akademik.

Pengguna memasukkan delapan fitur akademik yang tersedia hingga akhir
semester pertama. Aplikasi kemudian memproses input menggunakan model
final dan menampilkan prediksi beserta probabilitas untuk tiga kelas: -
**Dropout:** kategori mahasiswa yang pada dataset tercatat putus
studi. - **Enrolled:** kategori mahasiswa yang pada dataset tercatat
masih terdaftar. - **Graduate:** kategori mahasiswa yang pada dataset
tercatat telah menyelesaikan studi.

### 5. 🔄 What-if Analysis

What-if Analysis tersedia sebagai tab di dalam halaman **Simulasi
Prediksi**, bukan sebagai halaman navigasi terpisah.

Fitur ini membandingkan hasil prediksi profil awal dengan skenario
alternatif. Pengguna dapat mengubah dua variabel: - Jumlah unit mata
kuliah semester pertama yang berhasil diselesaikan (*approved units*). -
Nilai rata-rata semester pertama (*semester 1 grade*).

Aplikasi menampilkan: - Kelas prediksi profil awal dan skenario
alternatif. - Perbandingan probabilitas Dropout, Enrolled, dan
Graduate. - Grafik perbandingan skor kedua skenario. - Perubahan skor
probabilitas Dropout dalam poin persentase.

What-if Analysis menggunakan model final yang sama dan tidak melakukan
pelatihan ulang (*retraining*). Hasilnya menggambarkan respons model
terhadap perubahan input hipotetis, bukan hubungan sebab-akibat atau
jaminan hasil akademik mahasiswa.

### 6. ℹ️ Tentang

Halaman yang berisi informasi mengenai identitas, tujuan, teknologi,
sumber dataset, dan keterbatasan CampusCare.

------------------------------------------------------------------------

## 🛠️ Teknologi yang Digunakan

  Teknologi          Kegunaan
  ------------------ ------------------------------------------------
  Python             Bahasa pemrograman utama
  Streamlit          Framework pengembangan aplikasi web
  Pandas             Pengolahan dan manipulasi data
  NumPy              Operasi numerik
  Scikit-learn       Pipeline dan pemrosesan model Machine Learning
  Matplotlib         Visualisasi data
  Seaborn            Visualisasi statistik
  Altair             Visualisasi interaktif pada aplikasi
  Joblib             Penyimpanan dan pemuatan model
  Jupyter Notebook   Eksplorasi dan eksperimen data
  Git & GitHub       Version control dan kolaborasi project

------------------------------------------------------------------------

## 📂 Dataset

CampusCare menggunakan dataset:

**Predict Students' Dropout and Academic Success**

Sumber dataset: UCI Machine Learning Repository.

Informasi dataset: - Jumlah data: 4.424 baris. - Jumlah fitur pada
dataset sumber: 36 fitur. - Target klasifikasi: Dropout, Enrolled, dan
Graduate. - Sumber data: institusi pendidikan di Portugal. - Lisensi: CC
BY 4.0.

Dataset digunakan untuk keperluan edukasi, eksplorasi data, dan
pengembangan model klasifikasi.

**Sumber dataset:**

https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

------------------------------------------------------------------------

## 📁 Struktur Project

Struktur direktori utama CampusCare:

``` text
CampusCare/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── data.csv
│   └── README.txt
├── outputs/
│   ├── model.joblib
│   ├── metrics.json
│   ├── smoke_test_profiles.csv
│   ├── comparison.csv
│   ├── importance.csv
│   ├── confusion_matrix.csv
│   ├── classification_report.csv
│   └── ...artefak evaluasi lainnya
├── app.py
├── train.py
├── feature_engineering.py
├── input_schema.csv
├── CampusCare.ipynb
├── README.md
├── README_HANDOFF.md
├── requirements.txt
└── .gitignore
```

**Penjelasan file dan folder:**

  -----------------------------------------------------------------------
  File/Folder                         Fungsi
  ----------------------------------- -----------------------------------
  `.streamlit/`                       Konfigurasi tampilan aplikasi
                                      Streamlit

  `data/`                             Menyimpan dataset yang digunakan

  `outputs/`                          Menyimpan model final, metrik, dan
                                      artefak evaluasi

  `outputs/model.joblib`              Pipeline model Machine Learning
                                      final

  `outputs/metrics.json`              Metadata dan metrik model serta
                                      skema input

  `app.py`                            File utama untuk menjalankan
                                      aplikasi CampusCare

  `train.py`                          Fungsi pendukung pemuatan data dan
                                      preprocessing yang digunakan
                                      aplikasi

  `feature_engineering.py`            Definisi feature engineering yang
                                      dibutuhkan pipeline model

  `input_schema.csv`                  Dokumentasi skema fitur input model

  `CampusCare.ipynb`                  Notebook untuk eksplorasi dan
                                      eksperimen data

  `README_HANDOFF.md`                 Dokumentasi teknis handoff model
                                      dari tim Machine Learning

  `requirements.txt`                  Daftar library Python yang
                                      dibutuhkan

  `.gitignore`                        Mengatur file yang tidak disertakan
                                      dalam Git
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 💻 Persyaratan Sistem

Sebelum menjalankan CampusCare, pastikan perangkat telah memiliki: -
Python versi 3.11 atau versi yang kompatibel dengan dependensi
project. - Git. - Visual Studio Code atau editor kode lainnya. - Koneksi
internet untuk instalasi library dan pengambilan dataset jika
diperlukan.

------------------------------------------------------------------------

## ⚙️ Instalasi dan Konfigurasi

Ikuti langkah berikut untuk menjalankan CampusCare di perangkat lokal.

### 1. Clone Repository

``` bash
git clone https://github.com/difaa18/CampusCare.git
cd CampusCare
```

### 2. Membuat Virtual Environment

``` bash
python -m venv .venv
```

Aktifkan virtual environment.

**Windows PowerShell:**

``` powershell
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

``` bash
source .venv/bin/activate
```

### 3. Instalasi Library

``` bash
python -m pip install -r requirements.txt
```

### 4. Memastikan File Model Tersedia

Pastikan file berikut tersedia pada lokasi yang benar:

``` text
outputs/model.joblib
outputs/metrics.json
feature_engineering.py
```

File `feature_engineering.py` harus berada di direktori yang dapat
diakses Python karena diperlukan ketika pipeline model dimuat.

Model final yang digunakan aplikasi telah disediakan dalam repository
pada folder `outputs/`. Pengguna tidak perlu menjalankan proses training
ulang hanya untuk menggunakan fitur prediksi dan What-if Analysis.

### 5. Menyiapkan Dataset

Pastikan dataset tersedia sesuai konfigurasi aplikasi, umumnya pada:

``` text
data/data.csv
```

Jika file belum tersedia, unduh dataset resmi dari UCI Machine Learning
Repository dan letakkan sesuai lokasi yang dibutuhkan aplikasi.
Ketersediaan dataset diperlukan untuk fitur eksplorasi data.

------------------------------------------------------------------------

## 🚀 Menjalankan Aplikasi

Setelah instalasi selesai, jalankan:

``` bash
python -m streamlit run app.py
```

Streamlit akan menampilkan alamat aplikasi di terminal. Biasanya alamat
lokalnya:

``` text
http://localhost:8501
```

Buka alamat tersebut melalui browser untuk mengakses CampusCare.

Untuk menghentikan aplikasi, tekan `Ctrl + C` pada terminal yang
menjalankan Streamlit.

------------------------------------------------------------------------

## 🧭 Alur Penggunaan Aplikasi

1.  Jalankan aplikasi menggunakan Streamlit.
2.  Buka halaman **Beranda** untuk memahami tujuan dan gambaran umum
    aplikasi.
3.  Masuk ke **Eksplorasi Data** untuk melihat dataset, statistik
    deskriptif, dan visualisasi data akademik.
4.  Buka **Evaluasi Model** untuk memahami hasil evaluasi model Machine
    Learning.
5.  Masuk ke **Simulasi Prediksi** dan masukkan profil akademik untuk
    memperoleh hasil klasifikasi.
6.  Buka tab **What-if Analysis** untuk membandingkan profil awal dengan
    skenario alternatif.
7.  Kunjungi halaman **Tentang** untuk mengetahui informasi lebih lanjut
    mengenai project.

------------------------------------------------------------------------

## 🤖 Integrasi dan Metodologi Machine Learning

Aplikasi menggunakan model final berbentuk pipeline Machine Learning
yang disiapkan oleh tim Machine Learning dan disimpan pada
`outputs/model.joblib`.

Berdasarkan metadata model, model terpilih adalah **Random Forest**.
Pipeline menerima delapan fitur input akademik dari aplikasi. Lima fitur
turunan (*derived features*) dibentuk secara otomatis di dalam pipeline
melalui `feature_engineering.py`.

Delapan fitur input aplikasi meliputi: 1. Previous qualification
(grade). 2. Admission grade. 3. Curricular units 1st sem (credited). 4.
Curricular units 1st sem (enrolled). 5. Curricular units 1st sem
(evaluations). 6. Curricular units 1st sem (approved). 7. Curricular
units 1st sem (grade). 8. Curricular units 1st sem (without
evaluations).

Fitur turunan dihitung oleh pipeline, sehingga aplikasi tidak perlu
menambahkan kolom turunan secara manual. Urutan dan tipe input mengikuti
dokumentasi `input_schema.csv` dan metadata pada `outputs/metrics.json`.

Tahapan pengembangan model yang didokumentasikan dalam paket hasil ML
meliputi: 1. **Data Preparation:** menyiapkan dataset dan fitur yang
digunakan. 2. **Preprocessing dan Feature Engineering:** menangani data
melalui pipeline serta membentuk fitur turunan. 3. **Eksperimen Model:**
membandingkan kandidat model dan konfigurasi. 4. **Model Selection:**
memilih kandidat berdasarkan evaluasi cross-validation dengan macro-F1.
5. **Model Evaluation:** mengevaluasi model terpilih menggunakan artefak
evaluasi yang disediakan tim ML. 6. **Model Handoff:** menyimpan
pipeline, metadata, skema input, dan artefak evaluasi untuk
diintegrasikan ke aplikasi Streamlit.

Aplikasi CampusCare menggunakan model yang sudah tersedia. Menjalankan
`train.py` bukan langkah yang diperlukan untuk menggunakan model final
yang telah diintegrasikan.

------------------------------------------------------------------------

## 📦 Output Model

Artefak model dan evaluasi disimpan pada folder `outputs/`.

  -----------------------------------------------------------------------
  File                                Keterangan
  ----------------------------------- -----------------------------------
  `model.joblib`                      Pipeline model Random Forest final

  `metrics.json`                      Metrik evaluasi, metadata model,
                                      rentang, median, dan daftar fitur
                                      input

  `selection.json`                    Informasi pemilihan model

  `input_schema.csv`                  Skema fitur input yang
                                      didokumentasikan secara terpisah di
                                      root project

  `comparison.csv`                    Hasil perbandingan model

  `classification_report.csv`         Ringkasan metrik klasifikasi

  `confusion_matrix.csv`              Nilai confusion matrix

  `importance.csv`                    Informasi feature importance

  `class_distribution.csv`            Distribusi kelas target

  `smoke_test_profiles.csv`           Profil referensi untuk pengujian
                                      prediksi

  `ml_confusion_matrix.png`           Visualisasi confusion matrix

  `ml_cv_comparison.png`              Visualisasi perbandingan
                                      cross-validation

  `ml_permutation_importance.png`     Visualisasi permutation importance
  -----------------------------------------------------------------------

Folder `outputs/` juga memuat artefak eksperimen dan evaluasi pendukung
lainnya.

------------------------------------------------------------------------

## 🧪 Pengujian Aplikasi

Pengujian integrasi model dilakukan menggunakan tiga profil referensi
pada `outputs/smoke_test_profiles.csv`.

Pemeriksaan dilakukan dengan membandingkan kelas prediksi dan
probabilitas model lokal terhadap hasil referensi yang disediakan. Pada
pengujian integrasi yang dilakukan, ketiga profil menghasilkan kelas dan
probabilitas yang sesuai dengan referensi.

Pengujian fungsional aplikasi juga mencakup: - Membuka seluruh halaman
utama. - Menjalankan Simulasi Prediksi dan menampilkan probabilitas tiga
kelas. - Menjalankan What-if Analysis dengan mengubah unit lulus dan
nilai semester pertama. - Menampilkan perbandingan kelas prediksi,
probabilitas, grafik, dan delta skor Dropout.

Hasil pengujian fungsional tersebut menunjukkan bahwa alur utama
aplikasi dan integrasi What-if Analysis dapat dijalankan pada lingkungan
pengembangan.

------------------------------------------------------------------------

## ⚠️ Batasan Project

CampusCare memiliki beberapa keterbatasan yang perlu diperhatikan: -
Dataset berasal dari Portugal, bukan dari UNESA atau perguruan tinggi
Indonesia. - Hasil klasifikasi merupakan simulasi edukasi dan tidak
dapat dijadikan dasar keputusan akademik nyata. - Data yang digunakan
terbatas pada fitur akademik yang tersedia hingga akhir semester
pertama. - Validasi terhadap kondisi pendidikan lokal belum dilakukan. -
Pengujian fairness atau keadilan model belum dilakukan. - Hasil prediksi
bergantung pada kualitas data dan performa model. - What-if Analysis
menunjukkan perubahan keluaran model atas input hipotetis, bukan
hubungan sebab-akibat. - Hasil prediksi bukan kepastian mengenai masa
depan atau status akademik seseorang.

Pengguna disarankan menggunakan profil fiktif untuk mencoba fitur
simulasi dan tidak memasukkan data pribadi mahasiswa.

------------------------------------------------------------------------

## 👥 Tim Pengembang

CampusCare dikembangkan oleh **Kelompok 1** sebagai proyek Capstone
dalam program **Celerates Data Science & Generative AI Bootcamp**.

  No.   Nama Anggota                     NIM
  ----- -------------------------------- -------------
  1     Agia Nariswari Wardhana          24051214013
  
  2     Maria Elvaretta Cempaka Ayu S.   24051214033
  
  3     Devan Ra'Afi Firmansyah          24051214044
  
  4     Muhammad Difaa Ihlasulamal M.    24051214178
  
  5     Rabban Reksa Restungkara         24051214078

Project ini dikembangkan melalui kolaborasi tim yang mencakup
pengembangan aplikasi, pengolahan data, dan pengembangan model Machine
Learning.

------------------------------------------------------------------------

## 📚 Referensi

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021).
*Predict Students' Dropout and Academic Success* \[Dataset\]. UCI
Machine Learning Repository.

https://doi.org/10.24432/C5MC89

Lisensi dataset: Creative Commons Attribution 4.0 International (CC BY
4.0).

------------------------------------------------------------------------

**CampusCare --- Understanding Academic Data, Supporting Better
Insights.**
