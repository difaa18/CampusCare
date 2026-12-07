# CampusCare — Handoff Application Developer (Difaa)
7 Desember 2026 | sumber: artefak hasil running Colab kelompok, bukan training baru.

## Cara menggunakan
1. Backup source code aplikasi terbaru. Salin folder `outputs/` dari paket ini ke root aplikasi (ganti artefak MVP setelah backup).
2. Salin `feature_engineering.py` dan `campuscare_ml_final.py` ke root yang sama dengan `app.py`.
3. Pertahankan `train.py` lama jika `app.py` masih mengimpor FEATURES, LABELS, ROOT, load_data, preprocess. File lama tersebut bukan script training final. Eksperimen final dijalankan melalui `campuscare_ml_final.py` dan cell 20–27 notebook bersama. Jangan jalankan train.py lama karena dapat menimpa model dan metrik final.
4. Buat environment Python terpisah, sesuaikan versi model sebagaimana tercatat di metrics.json. Pertahankan dependensi UI yang sesuai source code terbaru. Python Colab 3.13.18; sklearn 1.6.1; pandas 2.2.3; joblib 1.6.0. Versi NumPy/SciPy tidak dicatat di metrics.json; verifikasi dari runtime pelatihan bila masih tersedia. Jangan klaim kompatibilitas versi lain tanpa uji.
5. Load model dari outputs/model.joblib. Gunakan DataFrame 8 kolom asli dalam urutan input_schema.csv. Feature engineering dan median imputation sudah tertanam dalam pipeline. Tidak perlu scaling atau menambahkan 5 kolom turunan secara manual. Modul feature_engineering.py harus dapat diimpor saat unpickle. Hanya load model dari sumber kelompok yang dipercaya.
6. Gunakan model.classes_ untuk memetakan hasil predict_proba; urutan hasil validasi Colab: Dropout, Enrolled, Graduate. Skor model belum dikalibrasi.
7. Aplikasi sebelumnya membaca outputs/comparison.csv; file tersebut sudah ada. Gunakan feature_scenario_comparison.csv untuk perbandingan awal 8 vs 13 fitur yang setara. comparison.csv berisi kandidat terbaik per algoritma dan skenario setelah optimasi, all_cv_experiments.csv berisi 26 kandidat.
8. Uji tiga profil pada smoke_test_profiles.csv, cek label dan skor terhadap hasil Colab (toleransi numerik). Cek rentang training dan konsistensi input: unit lulus dan unit tanpa evaluasi tidak melebihi enrolled. Jangan memaksa hasil agar cocok jika ada masalah versi; periksa penyebabnya.

## Model final
Random Forest, 300 trees, min_samples_leaf=8, class_weight=balanced, 13 fitur internal, 8 input pengguna. CV Macro F1 63.74%, test accuracy 68.14%, test Macro F1 63.78%, balanced accuracy 64.48%, dropout recall 63.73%. Test set telah digunakan pada evaluasi MVP; ini bukan validasi independen baru. Dataset Portugal, bukan data mahasiswa UNESA. Model untuk simulasi edukasi, bukan keputusan akademik otomatis.

## Data Analyst
- Maria_EDA_Awal.zip: data dictionary, audit, statistik, grafik EDA awal.
- Maria_Feature_Engineering_Final.zip: lima fitur turunan, EDA tambahan, kontrak data, split manifest. Modul feature_engineering.py identik dengan yang ada di paket ML.
- Kedua ZIP disimpan di folder referensi, bukan diekstrak ke outputs/ model. Tidak perlu mengunggah training_features_13.csv ke web publik.

## What-if Analysis (usulan, setelah integrasi inti lulus)
Tambahkan tab pada halaman Simulasi Prediksi. Gunakan profil fiktif awal, salin ke skenario alternatif; pengguna dapat menyesuaikan jumlah unit lulus dan nilai semester 1 dalam rentang valid. Tampilkan skor tiga kelas, kelas prediksi sebelum/sesudah, delta skor Dropout dalam poin persentase. Validasi kombinasi input. Jangan latih ulang model. Beri catatan bahwa perbandingan adalah respons model pada input hipotetis, bukan efek kausal atau jaminan hasil studi. SHAP dan batch prediction ditunda.

## Status
Paket disusun dari ZIP hasil Colab dan dua ZIP Maria; integritas arsip dan kesesuaian modul diperiksa. Belum dilakukan pengujian pemuatan model atau UI Streamlit dalam environment aplikasi terbaru Difaa. Source code aplikasi terbaru tidak disertakan karena versi terbaru masih dipegang ketua/Difaa.
