# Smart Parking Prediction System

Sistem klasifikasi berbasis *Machine Learning* untuk memprediksi status kepadatan area parkir (**Tersedia/Normal** vs. **Padat/Penuh**) menggunakan metodologi **CRISP-DM** dan algoritma **Random Forest Classifier**.

## Ringkasan Proyek

Model ini dirancang untuk memberikan peringatan dini terhadap potensi kepadatan parkir berdasarkan parameter waktu dan lingkungan, meliputi jam operasional, hari, status akhir pekan, kondisi cuaca, keberadaan acara khusus (*event*), serta suhu.

* **Target Klasifikasi:**
  * `0`: Tersedia / Normal (< 75% kapasitas)
  * `1`: Padat / Penuh (≥ 75% kapasitas atau ≥ 150 slot terisi)
* **Dataset:** 1.500 sampel dengan pembagian data *train/test* 80:20 secara *stratified*. Kolom `kendaraan_terisi` dieliminasi dari fitur prediktor untuk mencegah *data leakage*.

## Metodologi & Arsitektur

* **Bahasa & Library:** Python, Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn, Joblib.
* **Data Preprocessing:** Menggunakan `ColumnTransformer` dengan `SimpleImputer` dan `OneHotEncoder`. Penskalaan fitur numerik tidak diterapkan agar struktur percabangan pohon keputusan tetap menggunakan satuan asli (*human-readable*).
* **Validasi & Optimasi:** Evaluasi komparatif menggunakan *5-Fold Stratified Cross-Validation* terhadap Logistic Regression, Decision Tree, dan Random Forest, dilanjutkan optimasi *hyperparameter* dengan `GridSearchCV` (`n_estimators=150`, `max_depth=16`, `min_samples_leaf=2`).

## Hasil Evaluasi Model

Performa model final **Random Forest Classifier** pada data pengujian:

| Metrik | Nilai |
| :--- | :--- |
| Akurasi | 90,33% |
| Precision | 82,43% |
| Recall | 79,22% |
| F1-Score (Macro) | 87,17% |
| ROC-AUC | 0,9454 |
| Latensi Inferensi | 0,0865 ms / sampel |

## Struktur Repositori

* `smart_parking_prediction.ipynb` — Notebook utama berisi tahapan EDA, *preprocessing*, *benchmarking*, *hyperparameter tuning*, evaluasi, dan visualisasi.
* `output_uas_ai/` — Direktori hasil visualisasi (distribusi data, *Confusion Matrix*, kurva ROC-AUC, *Feature Importance*, dan struktur *Decision Tree*).

## Cara Menjalankan

1. Kloning repositori ini atau unduh file `smart_parking_prediction.ipynb`.
2. Buka file notebook menggunakan Google Colab atau Jupyter Notebook.
3. Jalankan seluruh sel secara berurutan (*Run All*).
