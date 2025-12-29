# Prediksi Kualitas Tidur dengan XGBoost + PCA

Aplikasi web untuk memprediksi kualitas tidur berdasarkan data kesehatan dan gaya hidup menggunakan model XGBoost dengan Principal Component Analysis (PCA).

## 📋 Fitur

- **Akurasi Tinggi**: Model mencapai akurasi 99.69% dengan PCA
- **Preprocessing Lengkap**: 
  - Label Encoding untuk fitur kategorikal
  - Z-score transformation (StandardScaler)
  - SMOTEENN untuk handling class imbalance
- **Aplikasi Web**: Interface berbasis Streamlit untuk prediksi real-time

## 🚀 Cara Menjalankan

### 1. Persiapan Model

Jalankan notebook `sleep_xgboost_pca.ipynb` hingga bagian **"Menyimpan Model untuk Deployment"** untuk menghasilkan file model:
- `models/pca_model.pkl`
- `models/xgb_model.pkl`
- `models/preprocessor.pkl`
- `models/model_info.json`

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Jalankan Aplikasi Web

```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser pada `http://localhost:8501`

## 📊 Struktur Proyek

```
riset/
├── Dataset/
│   └── Sleep_health_and_lifestyle_dataset.csv
├── models/                    # Folder untuk model (dibuat setelah training)
│   ├── pca_model.pkl
│   ├── xgb_model.pkl
│   ├── preprocessor.pkl
│   └── model_info.json
├── sleep_xgboost_pca.ipynb    # Notebook untuk training model
├── app.py                     # Aplikasi web Streamlit
├── requirements.txt           # Dependencies
└── README.md                  # Dokumentasi
```

## 🎯 Cara Menggunakan Aplikasi Web

1. **Buka aplikasi** di browser setelah menjalankan `streamlit run app.py`
2. **Isi form input** dengan data:
   - Informasi demografis (Umur, Jenis Kelamin, Pekerjaan)
   - Aktivitas fisik (Langkah harian, Tingkat aktivitas)
   - Kesehatan (BMI, Tekanan darah, Detak jantung, Durasi tidur)
   - Gaya hidup (Tingkat stres, Frekuensi olahraga)
3. **Klik tombol "Prediksi Kualitas Tidur"**
4. **Lihat hasil prediksi** dan rekomendasi yang diberikan

## 📈 Performa Model

- **Akurasi**: 99.69%
- **MAE**: 0.0154
- **RMSE**: 0.0626
- **R² Score**: 0.9974
- **PCA Components**: 11 (99% variance retained)

## 🔧 Teknologi yang Digunakan

- **Python 3.8+**
- **XGBoost**: Model machine learning
- **Scikit-learn**: Preprocessing dan PCA
- **Streamlit**: Framework untuk aplikasi web
- **Pandas & NumPy**: Data manipulation

## ⚠️ Catatan Penting

1. **Model harus sudah ditraining** sebelum menjalankan aplikasi web
2. **Pastikan folder `models/`** berisi semua file yang diperlukan
3. **Input harus valid** untuk hasil prediksi yang akurat

## 📝 Lisensi

Proyek ini dibuat untuk keperluan riset dan pembelajaran.


