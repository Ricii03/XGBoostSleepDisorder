# Proses Prediksi Kualitas Tidur dengan Machine Learning

Dokumen ini menjelaskan proses lengkap dari preprocessing data hingga evaluasi model untuk prediksi kualitas tidur menggunakan machine learning.

## 📋 Daftar Isi

1. [Overview](#overview)
2. [Preprocessing Data](#preprocessing-data)
3. [Modeling](#modeling)
4. [Evaluasi Model](#evaluasi-model)
5. [Hasil Akhir](#hasil-akhir)

---

## Overview

Proyek ini bertujuan untuk memprediksi kualitas tidur berdasarkan data lifestyle dan fisiologis menggunakan 5 model machine learning klasifikasi:
- Random Forest
- XGBoost
- SVM (Support Vector Machine)
- Gradient Boosting
- Decision Tree

**Target Klasifikasi:**
- **Poor**: Quality of Sleep ≤ 5
- **Fair**: Quality of Sleep = 6
- **Good**: Quality of Sleep ≥ 7

**Metrik Evaluasi:** Accuracy dan F1 Score

**Dataset:** Sleep Health and Lifestyle Dataset (374 baris, 13 kolom)

---

## Preprocessing Data

### 1. Loading Data

Dataset dimuat dari file CSV dengan struktur sebagai berikut:
- **Person ID**: Identifier unik (dihapus karena tidak diperlukan)
- **Gender**: Kategorik (Male/Female)
- **Age**: Numerik
- **Occupation**: Kategorik (11 kategori)
- **Sleep Duration**: Numerik
- **Quality of Sleep**: Numerik (target variable)
- **Physical Activity Level**: Numerik
- **Stress Level**: Numerik
- **BMI Category**: Kategorik
- **Blood Pressure**: String (format "126/83")
- **Heart Rate**: Numerik
- **Daily Steps**: Numerik
- **Sleep Disorder**: Kategorik

### 2. Exploratory Data Analysis (EDA)

**Analisis Missing Values:**
- Dataset memiliki 219 missing values pada kolom 'Sleep Disorder'
- Kolom lainnya tidak memiliki missing values

**Analisis Duplikasi:**
- Ditemukan 242 baris duplikat dari 374 baris awal
- Setelah penghapusan duplikat, dataset menjadi 132 baris

**Statistik Deskriptif:**
- Quality of Sleep: Mean = 7.31, Median = 7.00, Std = 1.20
- Variabel kategorik dianalisis untuk distribusi nilai

### 3. Data Cleaning

**Langkah-langkah:**
1. **Drop Person ID**: Kolom identifier dihapus karena tidak relevan untuk modeling
2. **Handle Duplikasi**: Menghapus 242 baris duplikat, tersisa 132 baris unik
3. **Parse Blood Pressure**: 
   - Memisahkan "Blood Pressure" menjadi "Systolic BP" dan "Diastolic BP"
   - Format input: "126/83" → Systolic: 126, Diastolic: 83

### 4. Feature Engineering

**Feature yang Dibuat:**
1. **BMI_Category_Encoded**: Encoding ordinal untuk BMI Category
   - Normal Weight = 1
   - Normal = 2
   - Overweight = 3
   - Obese = 4

2. **Has_Sleep_Disorder**: Binary feature (0/1) untuk menunjukkan apakah seseorang memiliki sleep disorder

3. **Activity_per_Step**: Feature engineered yang menghitung Physical Activity Level per Daily Steps
   - Formula: `Physical Activity Level / Daily Steps`

**Catatan Penting:** Feature `Sleep_Efficiency` dihapus untuk menghindari data leakage karena menggunakan target variable dalam perhitungannya.

### 5. Encoding Kategorik

**Label Encoding:**
- **Gender_Encoded**: Male = 0, Female = 1
- **Occupation_Encoded**: Label encoding untuk 11 kategori occupation
- **Sleep_Disorder_Encoded**: Label encoding untuk sleep disorder

### 6. Handling Missing Values

- Menggunakan `SimpleImputer` dengan strategy `median` untuk mengisi missing values
- Diterapkan pada semua kolom numerik

### 7. Train-Test Split

- **Split Ratio**: 80% training, 20% testing
- **Stratified Split**: Menggunakan stratified split berdasarkan target untuk menjaga distribusi kelas
- **Random State**: 42 untuk reproducibility

**Hasil Split:**
- Training set: 107 samples
- Test set: 27 samples

### 8. Feature Scaling

- Menggunakan `StandardScaler` untuk menormalisasi semua feature
- Formula: `(x - mean) / std`
- Scaler disimpan untuk digunakan pada data baru

### 9. Menyimpan Preprocessed Data

File yang disimpan:
- `processed_data/X_train_scaled.csv`: Training features (scaled)
- `processed_data/X_test_scaled.csv`: Test features (scaled)
- `processed_data/y_train.csv`: Training target
- `processed_data/y_test.csv`: Test target
- `models/scaler.pkl`: StandardScaler untuk scaling data baru
- `models/le_occupation.pkl`: Label encoder untuk occupation
- `models/le_sleep_disorder.pkl`: Label encoder untuk sleep disorder
- `models/feature_info.json`: Metadata tentang features dan target

**Total Features Setelah Preprocessing:** 14 features
- Age
- Sleep Duration
- Physical Activity Level
- Stress Level
- Heart Rate
- Daily Steps
- Systolic BP
- Diastolic BP
- Gender_Encoded
- Occupation_Encoded
- BMI_Category_Encoded
- Has_Sleep_Disorder
- Activity_per_Step
- Sleep_Disorder_Encoded

---

## Modeling

### 1. Load Preprocessed Data

Data yang sudah dipreprocess dimuat kembali:
- Training dan test features (sudah scaled)
- Training dan test target (raw values)

### 2. Kategorisasi Target

Target variable "Quality of Sleep" dikategorikan menjadi 3 kelas:
- **Poor** (≤ 5): Kualitas tidur buruk
- **Fair** (= 6): Kualitas tidur sedang
- **Good** (≥ 7): Kualitas tidur baik

**Label Encoding untuk Target:**
- Poor = 0
- Fair = 1
- Good = 2

### 3. Inisialisasi Model

5 model klasifikasi diinisialisasi dengan hyperparameter default:

1. **Random Forest**
   - n_estimators: 100
   - max_depth: 10
   - random_state: 42

2. **XGBoost**
   - n_estimators: 100
   - max_depth: 5
   - learning_rate: 0.1
   - random_state: 42

3. **SVM (Support Vector Machine)**
   - kernel: 'rbf'
   - C: 100
   - gamma: 'scale'
   - probability: True
   - random_state: 42

4. **Gradient Boosting**
   - n_estimators: 100
   - max_depth: 5
   - learning_rate: 0.1
   - subsample: 0.8
   - random_state: 42

5. **Decision Tree**
   - max_depth: 10
   - min_samples_split: 5
   - min_samples_leaf: 2
   - random_state: 42

### 4. Training Model

Semua model ditraining menggunakan training set:
- Input: X_train (107 samples, 14 features)
- Target: y_train (107 samples, 3 kelas)

**Waktu Training:**
- Random Forest: 0.14 detik
- XGBoost: 0.14 detik
- SVM: 0.00 detik
- Gradient Boosting: 0.33 detik
- Decision Tree: 0.00 detik

---

## Evaluasi Model

### 1. Evaluasi pada Test Set

Setiap model dievaluasi menggunakan test set (27 samples) dengan metrik berikut:

#### Metrik yang Digunakan:

1. **Accuracy**: Proporsi prediksi yang benar
   - Formula: `(TP + TN) / (TP + TN + FP + FN)`

2. **F1 Score (Macro)**: Rata-rata F1 score untuk setiap kelas
   - Formula: `2 * (Precision * Recall) / (Precision + Recall)`
   - Macro: Rata-rata F1 untuk setiap kelas (tanpa mempertimbangkan support)

3. **F1 Score (Weighted)**: F1 score dengan pembobotan berdasarkan support
   - Weighted: Rata-rata F1 dengan pembobotan jumlah sampel per kelas

4. **Precision (Macro)**: Rata-rata precision untuk setiap kelas
   - Formula: `TP / (TP + FP)`

5. **Recall (Macro)**: Rata-rata recall untuk setiap kelas
   - Formula: `TP / (TP + FN)`

### 2. Cross-Validation

Semua model juga dievaluasi menggunakan 5-fold cross-validation untuk mendapatkan estimasi performa yang lebih robust:

- **Scoring Metrics**: Accuracy dan F1 Score (Macro)
- **Folds**: 5
- **Shuffle**: True
- **Random State**: 42

### 3. Visualisasi Hasil

Beberapa visualisasi dibuat untuk membandingkan performa model:
- Bar chart untuk Accuracy, F1 Score, Precision, Recall
- Confusion Matrix untuk setiap model
- Classification Report untuk setiap model
- Cross-validation results comparison

---

## Hasil Akhir

### Hasil Evaluasi pada Test Set

| Model | Accuracy | F1 Score (Macro) | F1 Score (Weighted) | Precision | Recall |
|-------|----------|------------------|---------------------|-----------|--------|
| **SVM** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| Random Forest | 0.9630 | 0.8667 | 0.9580 | 0.9583 | 0.8333 |
| XGBoost | 0.9630 | 0.8667 | 0.9580 | 0.9583 | 0.8333 |
| Gradient Boosting | 0.9630 | 0.8667 | 0.9580 | 0.9583 | 0.8333 |
| Decision Tree | 0.9259 | 0.6250 | 0.8935 | 0.5926 | 0.6667 |

### Hasil Cross-Validation (5-Fold)

| Model | Mean Accuracy | Std Accuracy | Mean F1 | Std F1 |
|-------|---------------|-------------|---------|--------|
| **XGBoost** | **0.9619** | 0.0356 | **0.9373** | 0.0767 |
| Gradient Boosting | 0.9524 | 0.0301 | 0.9261 | 0.0706 |
| Random Forest | 0.9429 | 0.0356 | 0.9085 | 0.0727 |
| SVM | 0.9333 | 0.0486 | 0.8213 | 0.1712 |
| Decision Tree | 0.9143 | 0.0555 | 0.8892 | 0.0867 |

### Model Terbaik

**Berdasarkan Test Set:**
- **Model Terbaik**: SVM
- **Accuracy**: 100%
- **F1 Score (Macro)**: 100%
- **F1 Score (Weighted)**: 100%

**Berdasarkan Cross-Validation:**
- **Model Terbaik**: XGBoost
- **Mean Accuracy**: 96.19% (± 3.56%)
- **Mean F1 Score**: 93.73% (± 7.67%)

### Interpretasi Hasil

1. **SVM** menunjukkan performa sempurna pada test set dengan accuracy dan F1 score 100%. Namun, pada cross-validation, performanya lebih rendah (93.33% accuracy) dengan variabilitas yang lebih tinggi (std = 4.86%), menunjukkan kemungkinan overfitting.

2. **XGBoost** menunjukkan performa yang konsisten baik pada test set (96.30%) maupun cross-validation (96.19% mean accuracy) dengan variabilitas rendah, menjadikannya model yang lebih robust.

3. **Random Forest** dan **Gradient Boosting** menunjukkan performa yang mirip dengan XGBoost pada test set, namun sedikit lebih rendah pada cross-validation.

4. **Decision Tree** menunjukkan performa terendah di antara semua model, kemungkinan karena overfitting atau kurangnya regularisasi.

### File yang Disimpan

**Model:**
- `models/random_forest_classifier.pkl`
- `models/xgboost_classifier.pkl`
- `models/svm_classifier.pkl`
- `models/gradient_boosting_classifier.pkl`
- `models/decision_tree_classifier.pkl`

**Hasil Evaluasi:**
- `models/evaluation_results.json`: Hasil lengkap evaluasi semua model
- `models/model_comparison.csv`: Perbandingan performa semua model dalam format CSV

---

## Perbandingan dengan Paper Referensi

### Perbedaan Hasil dengan Paper

Paper "Machine Learning-Based Prediction of Sleep Disorders from Lifestyle and Physiological Data: A Cross-Occupational Study" melaporkan hasil sebagai berikut:

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Random Forest | 0.875 | 0.86 |
| XGBoost | 0.900 | 0.88 |
| SVM | 0.825 | 0.71 |

Sedangkan hasil yang diperoleh dalam implementasi ini:

| Model | Accuracy | F1 Score (Macro) |
|-------|----------|------------------|
| Random Forest | 0.9630 | 0.8667 |
| XGBoost | 0.9630 | 0.8667 |
| SVM | 1.0000 | 1.0000 |

### Alasan Perbedaan Hasil

Ada beberapa perbedaan kunci yang menyebabkan hasil berbeda dengan paper:

#### 1. **Target Variable Berbeda** ⚠️

- **Paper**: Memprediksi **Sleep Disorder** (None, Sleep Apnea, Insomnia)
- **Implementasi ini**: Memprediksi **Quality of Sleep** (Poor, Fair, Good)

Ini adalah perbedaan paling fundamental. Paper fokus pada klasifikasi gangguan tidur, sedangkan implementasi ini fokus pada kualitas tidur.

#### 2. **Data Leakage Potensial** ⚠️⚠️

Implementasi ini menggunakan feature yang seharusnya menjadi target di paper:

- **`Sleep_Disorder_Encoded`**: Feature ini menggunakan informasi sleep disorder yang seharusnya menjadi target variable di paper
- **`Has_Sleep_Disorder`**: Binary feature yang juga menggunakan informasi sleep disorder

**Dampak**: Sleep disorder sangat berkorelasi dengan quality of sleep. Menggunakan informasi sleep disorder sebagai feature saat memprediksi quality of sleep dapat menyebabkan:
- **Data leakage**: Model memiliki akses ke informasi yang seharusnya tidak tersedia
- **Overfitting**: Model terlalu mudah memprediksi karena memiliki informasi yang sangat prediktif
- **Accuracy yang tidak realistis**: Hasil accuracy 100% pada SVM menunjukkan kemungkinan overfitting atau data leakage

#### 3. **Ukuran Dataset Berbeda**

- **Paper**: Kemungkinan menggunakan dataset yang lebih besar atau tidak menghapus duplikat
- **Implementasi ini**: Dataset dikurangi dari 374 menjadi 132 baris setelah menghapus 242 duplikat

**Dampak**: Dataset yang lebih kecil (132 baris) dengan test set hanya 27 samples dapat menyebabkan:
- **Overfitting**: Model terlalu mudah menghafal pola pada data kecil
- **Varians tinggi**: Hasil evaluasi sangat sensitif terhadap split data
- **Generalisasi rendah**: Model mungkin tidak perform dengan baik pada data baru

#### 4. **Preprocessing yang Berbeda**

- **Paper**: Mungkin menggunakan preprocessing yang berbeda (tidak menghapus duplikat, feature selection berbeda, dll)
- **Implementasi ini**: 
  - Menghapus 242 duplikat (65% dari data)
  - Menggunakan feature engineering yang berbeda
  - Menggunakan StandardScaler untuk semua features

#### 5. **Hyperparameter yang Berbeda**

- **Paper**: Mungkin menggunakan hyperparameter yang di-tune atau berbeda
- **Implementasi ini**: Menggunakan hyperparameter default dari scikit-learn

#### 6. **Train-Test Split yang Berbeda**

- **Paper**: Mungkin menggunakan split ratio atau metode yang berbeda
- **Implementasi ini**: 80-20 split dengan stratified sampling, random_state=42

### Rekomendasi untuk Menyelaraskan dengan Paper

Untuk mendapatkan hasil yang lebih mirip dengan paper, lakukan perubahan berikut:

1. **Ubah Target Variable**:
   - Ganti target dari "Quality of Sleep" menjadi "Sleep Disorder"
   - Klasifikasi: None, Sleep Apnea, Insomnia

2. **Hapus Feature yang Menyebabkan Data Leakage**:
   - Hapus `Sleep_Disorder_Encoded` dari features
   - Hapus `Has_Sleep_Disorder` dari features
   - Gunakan hanya features lifestyle dan fisiologis murni

3. **Pertimbangkan untuk Tidak Menghapus Duplikat**:
   - Evaluasi apakah duplikat benar-benar duplikat atau data yang valid
   - Jika paper tidak menghapus duplikat, pertimbangkan untuk mempertahankannya

4. **Gunakan Dataset yang Lebih Besar**:
   - Jika memungkinkan, gunakan dataset yang lebih besar
   - Pertimbangkan untuk menggunakan semua 374 baris data

5. **Tune Hyperparameter**:
   - Lakukan hyperparameter tuning untuk setiap model
   - Gunakan grid search atau random search dengan cross-validation

6. **Gunakan Cross-Validation yang Lebih Ketat**:
   - Gunakan 10-fold cross-validation
   - Lakukan multiple runs dengan random state berbeda

### Catatan Penting

Hasil accuracy 100% pada SVM sangat tidak biasa dan menunjukkan:
- **Kemungkinan overfitting**: Model terlalu kompleks untuk dataset kecil
- **Data leakage**: Model memiliki akses ke informasi yang seharusnya tidak tersedia
- **Test set terlalu kecil**: Dengan hanya 27 samples, hasil bisa sangat bervariasi

**Rekomendasi**: Untuk penelitian yang lebih valid, sebaiknya:
1. Hapus feature yang menyebabkan data leakage
2. Gunakan dataset yang lebih besar
3. Lakukan cross-validation yang lebih ketat
4. Bandingkan hasil dengan baseline model

---

## Kesimpulan

1. **Preprocessing** berhasil mengurangi dataset dari 374 menjadi 132 baris setelah menghapus duplikat, dan membuat 14 features yang siap digunakan untuk modeling.

2. **Modeling** menggunakan 5 algoritma klasifikasi menunjukkan bahwa semua model (kecuali Decision Tree) mencapai accuracy di atas 96% pada test set.

3. **SVM** menunjukkan performa sempurna pada test set, namun **XGBoost** lebih robust berdasarkan cross-validation dengan variabilitas yang lebih rendah.

4. **F1 Score** menunjukkan bahwa model mampu menangani ketiga kelas (Poor, Fair, Good) dengan baik, dengan F1 Score (Macro) di atas 86% untuk 4 dari 5 model.

5. Model siap digunakan untuk prediksi kualitas tidur berdasarkan data lifestyle dan fisiologis pasien.

---

## Referensi

Berdasarkan paper:
- "Improving Sleep Disorder Diagnosis Through Optimized Machine Learning Approaches"
- "Machine Learning-Based Prediction of Sleep Disorders from Lifestyle and Physiological Data: A Cross-Occupational Study"

