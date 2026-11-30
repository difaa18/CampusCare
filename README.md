# CampusCare — starter capstone Celerates DSGA
Usulan proyek pendidikan KDD: klasifikasi status studi pada akhir durasi normal program, dari data hingga akhir semester pertama. Prototipe, bukan sistem keputusan akademik nyata.

## Dataset
Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). Predict Students' Dropout and Academic Success [Dataset]. UCI. https://doi.org/10.24432/C5MC89 — CC BY 4.0. Data 4.424 baris, 36 fitur; bukan data UNESA.
1. Buka https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success dan klik Download.
2. Ekstrak `data.csv` ke `data/data.csv`. Jika tidak tersedia lokal, train.py mencoba mengambil CSV resmi secara otomatis.
3. Pakai Python 3.11 atau 3.12, dari terminal folder proyek jalankan:
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```
Notebook `CampusCare.ipynb` dapat dijalankan dari folder proyek (untuk Colab, upload ZIP, ekstrak dan pindah working directory ke folder berisi train.py). Jalankan semua sel dan simpan output aktual. Jangan gunakan hasil dari data simulasi sebagai hasil riset.

## Metode
8 fitur akademik tersedia hingga akhir semester 1; label Dropout, Enrolled, Graduate. Pembagian stratified 80/20, seed 42; imputasi dan scaling dalam pipeline. Lima model + baseline mayoritas. Pemilihan berdasar macro-F1 5-fold CV hanya pada training; evaluasi final pada test. Tidak ada tuning besar. Simpan metrik, confusion matrix, importance, model di outputs/.

## Deployment
Setelah training, pastikan outputs/ berisi model.joblib dan metrik CSV/JSON serta data/data.csv. Push file proyek ke GitHub (jangan sertakan .venv), buka https://share.streamlit.io/, buat aplikasi dari repo dengan entrypoint app.py, pilih Python 3.11/3.12. Uji link dan semua halaman. Jangan upload data pribadi atau file instruksi internal Celerates. Gunakan hanya dataset berlisensi publik dengan atribusi.

## Status dan keterbatasan
Kode starter belum dijalankan pada dataset UCI penuh karena akses unduhan lingkungan pembuatan gagal. Belum ada nilai akurasi aktual atau URL deployment. Wajib jalankan notebook, validasi output, uji aplikasi dan dokumentasikan hasil sebelum pengumpulan. Data berasal dari Portugal; tidak tervalidasi lokal, tanpa split waktu karena tahun tidak tersedia sebagai fitur, fairness belum diuji. Gunakan hanya untuk demonstrasi dengan profil fiktif dan analitik agregat.
