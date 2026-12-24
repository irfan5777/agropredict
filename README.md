# 🌱 AgroPredict — Sistem Rekomendasi Tanaman Terbaik Berbasis N-P-K & Cuaca

**AgroPredict** adalah aplikasi web *Machine Learning* dan *Deep Learning* berbasis **Streamlit** untuk merekomendasikan komoditas tanaman paling optimal berdasarkan kandungan unsur hara tanah (**Nitrogen, Fosfor, Kalium, pH**) dan kondisi iklim mikro (**suhu, kelembapan, curah hujan, kelembapan tanah, penyinaran matahari, dan kecepatan angin**).

🔗 **Live Demo:** [https://agropredict-app.streamlit.app](https://agropredict-app.streamlit.app)

---

## 📌 Deskripsi Proyek

Ketidakcocokan antara jenis tanaman yang ditanam dengan kondisi hara tanah serta iklim setempat sering menurunkan produktivitas panen dan menyebabkan pemborosan pupuk. **AgroPredict** membandingkan dua model data tabular—**Feedforward Neural Network (PyTorch FNN)** dan **Random Forest Classifier**—untuk mengklasifikasikan kondisi lahan ke dalam **22 rekomendasi jenis tanaman** secara *real-time* maupun *batch* CSV.

---

## 📊 Sumber Dataset & Rekayasa Fitur (Data Tabular)

- **Sumber Dataset Utama:** [Crop Recommendation Dataset (Kaggle)](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) oleh `atharvaingle` (2.200 baris asli, 22 kelas tanaman).
- **Augmentasi & Ekspansi Fitur:** Dilakukan augmentasi statistik berbasis distribusi empiris dataset Kaggle hingga **22.000 baris seimbang** (1.000 sampel/tanaman) dan ekspansi menjadi **14 kolom** (7 fitur inti Kaggle + 3 fitur iklim mikro `soil_moisture`, `sunlight_hours`, `wind_speed` + 3 fitur *feature engineering* `total_npk`, `np_ratio`, `thi_index` + 1 target `label`).
- **Pembagian Data (*Stratified Split*):** 80% Data Latih (**17.600 baris**) dan 20% Data Uji (**4.400 baris**).

---

## 🧠 Deskripsi Model

1. **Feedforward Neural Network (PyTorch FNN):** Arsitektur *Multi-Layer Perceptron* 4 lapis (`13 → 128 → 64 → 32 → 22`) dengan `BatchNorm1d`, aktivasi `ReLU`, `Dropout` (`0.20` & `0.15`), *optimizer* `AdamW`, *scheduler* `ReduceLROnPlateau`, dan normalisasi `StandardScaler`.
2. **Random Forest Classifier (Scikit-Learn):** Model *ensemble* 140 pohon keputusan (`max_depth=18`, `min_samples_leaf=2`) yang cepat dilatih dan menghasilkan peringkat kontribusi fitur (*Gini Feature Importance*).

---

## 📈 Hasil & Analisis Perbandingan Model

Evaluasi pada **4.400 data uji** (200 sampel per tanaman):

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Waktu Latih |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Feedforward Neural Network (FNN)** | **98.27%** | **98.32%** | **98.27%** | **98.27%** | 15.47 dtk |
| **Random Forest** | 98.07% | 98.10% | 98.07% | 98.06% | **1.07 dtk** |

> **Analisis Singkat:** Kedua model mencapai performa sangat tinggi di atas 98% pada 22 kelas tanaman. **Feedforward Neural Network (FNN)** unggul tipis di seluruh metrik klasifikasi (**98,27%** vs **98,07%**) karena mampu memetakan batas keputusan non-linear antar variabel kontinu tanah dan cuaca, sedangkan **Random Forest** jauh lebih cepat dilatih (**1,07 dtk** vs **15,47 dtk**) serta memberikan interpretabilitas kontribusi fitur (fitur paling berpengaruh meliputi `rainfall`, `humidity`, `K`, dan fitur rekayasa `total_npk`).

### Visualisasi Evaluasi

| Confusion Matrix — FNN | Confusion Matrix — Random Forest |
| :---: | :---: |
| ![Confusion Matrix FNN](models/cm_fnn.png) | ![Confusion Matrix Random Forest](models/cm_rf.png) |

| Learning Curve FNN | Feature Importance Random Forest |
| :---: | :---: |
| ![Learning Curve FNN](models/learning_curve_fnn.png) | ![Feature Importance RF](models/feature_importance_rf.png) |

---

## ✨ Fitur Aplikasi Web

- **Rekomendasi Tanaman Real-Time:** Input slider N-P-K, pH, dan cuaca + tombol preset profil lahan + radar chart profil lahan + perbandingan FNN vs Random Forest.
- **Prediksi Batch (CSV):** Unggah beberapa petak lahan sekaligus, pilih model (`Ensemble`, `FNN`, atau `Random Forest`), tampilkan distribusi rekomendasi, dan unduh hasilnya.
- **Dashboard Evaluasi Model:** Tabel metrik, grafik batang Plotly, *Confusion Matrix*, *Learning Curve*, dan *Feature Importance*.
- **Dokumentasi & Metodologi:** Rincian sumber dataset, rumus rekayasa fitur, dan arsitektur model.

---

## 🚀 Instalasi & Menjalankan Lokal

```bash
git clone [https://github.com/irfan5777/agropredict.git](https://github.com/irfan5777/agropredict.git)
cd agropredict
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

---

## 👤 Pengembang

**Muhammad Shohibul Irfan** (NIM: `202510370110256`)  
Program Studi Informatika — Universitas Muhammadiyah Malang