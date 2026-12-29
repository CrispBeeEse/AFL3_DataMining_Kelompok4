# Prediksi Risiko Penyakit Jantung untuk Skrining Awal

Proyek akhir AFL 3 Data Mining, Program Studi Sistem Informasi, Universitas Ciputra Surabaya.
Topik: **Classification**.

Proyek ini membuat model yang membantu klinik pratama dan puskesmas menyaring pasien berisiko sakit jantung sebelum dirujuk ke dokter spesialis. Model ini alat bantu skrining, bukan pengganti diagnosis dokter.

## Kelompok 4

| Nama | NIM | Bagian |
|---|---|---|
| Kelson Gilbert | 0706022410021 | Business Understanding, Data Understanding, Data Cleaning & EDA |
| Nicholas Christopher Gunawan | 0706022410024 | Data Transformation, Feature Selection, Modeling & Hyperparameter Tuning |
| Giselle Neyva Siahaya | 0706022310030 | Model Evaluation, Interpretation & Business Recommendations |

## Ringkasan hasil

Model terpilih: **Gradient Boosting** (`learning_rate=0.05`, `max_depth=1`, `n_estimators=200`).

| Model (sesudah tuning) | Recall CV | F1 CV | Accuracy test | Precision test | Recall test | F1 test | Pasien sakit terlewat (FN) |
|---|---|---|---|---|---|---|---|
| Decision Tree | 0.832 | 0.772 | 0.800 | 0.786 | 0.786 | 0.786 | 6 dari 28 |
| Random Forest | 0.787 | 0.806 | 0.817 | 0.815 | 0.786 | 0.800 | 6 dari 28 |
| **Gradient Boosting** | 0.806 | 0.811 | **0.850** | **0.828** | **0.857** | **0.842** | **4 dari 28** |

- **Recall** diprioritaskan karena pasien sakit yang terlewat (False Negative) jauh lebih berbahaya daripada alarm palsu.
- Model dipilih dari hasil cross-validation, bukan dari data test. Kalau Recall-nya setara (selisih kurang dari 1 pasien sakit per fold), dipilih F1 tertinggi.
- Tiga fitur paling berpengaruh: `ca` (pembuluh darah utama), `thal` (tes thallium), dan `cp` (tipe nyeri dada).
- Kalau cuma pakai pemeriksaan dasar puskesmas, Recall CV turun dari 0.806 ke 0.761. Karena itu kami menyarankan skrining dua tahap.
- Data test cuma 60 pasien, jadi beda 1-2 pasien antar model jangan dianggap mutlak.

![Confusion matrix](figures/12_confusion_matrix.png)

![Perbandingan model](figures/13_perbandingan_model.png)

## Dataset

- Sumber: [Heart Disease Dataset, Kaggle (johnsmith88)](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
- Ukuran asli: 1.025 baris, 14 kolom
- Setelah dibersihkan: 296 baris (723 duplikat dan 6 baris berkode tidak valid dihapus)

| Kolom | Arti | Jenis atribut |
|---|---|---|
| `age` | Usia (tahun) | Continuous |
| `sex` | Jenis kelamin (1 = laki-laki) | Binary |
| `cp` | Tipe nyeri dada (0-3) | Nominal |
| `trestbps` | Tekanan darah istirahat (mm Hg) | Continuous |
| `chol` | Kolesterol (mg/dl) | Continuous |
| `fbs` | Gula darah puasa > 120 mg/dl | Binary |
| `restecg` | Hasil EKG istirahat (0-2) | Nominal |
| `thalach` | Detak jantung maksimum | Continuous |
| `exang` | Nyeri dada saat olahraga | Binary |
| `oldpeak` | Penurunan segmen ST | Continuous |
| `slope` | Kemiringan segmen ST (0-2) | Ordinal |
| `ca` | Jumlah pembuluh darah utama (0-3) | Discrete |
| `thal` | Hasil tes thallium (1-3) | Nominal |
| `target` | Label kelas | Binary |

### Catatan penting soal label

Halaman Kaggle menulis `target = 1` berarti sakit, tapi datanya menunjukkan kebalikannya: pasien `target = 1` lebih muda, detak jantung maksimumnya lebih tinggi, dan lebih jarang nyeri dada saat olahraga. Masalah ini juga dibahas oleh [Tyler Burleigh](https://tylerburleigh.com/blog/2020/03/20) dan [Pebblous](https://blog.pebblous.ai/blog/uci-heart-disease-chest-pain-reversed/en/). Di notebook, label dibalik menjadi kolom `sakit` (1 = sakit, 0 = tidak sakit).

## Alur CRISP-DM

1. **Business Understanding**: menentukan tujuan skrining dan alasan mengejar Recall.
2. **Data Understanding**: jenis atribut, `df.info()`, `df.describe()`, dan pengecekan arti label.
3. **Data Preparation**
   - Hapus duplikat supaya tidak terjadi data leakage dan overfitting. Kalau dibiarkan, 196 dari 205 baris test punya kembaran di data train dan akurasi Random Forest tampak 97%.
   - Deteksi outlier dengan boxplot dan IQR. Outlier tidak dihapus karena nilainya masih masuk akal secara medis.
   - EDA univariate, bivariate, dan multivariate, plus data binning usia.
   - Train-test split 80:20, lalu cek keseimbangan kelas. SMOTE dicoba di data train, tapi tidak dipakai karena kelasnya sudah seimbang (54:46).
   - Z-Score Standardization dengan `StandardScaler`.
   - Feature selection dengan Feature Importance (Gini/Entropy) dan Permutation Importance. Kolom `restecg` dibuang.
4. **Modeling**: Decision Tree, Random Forest (Bagging), dan Gradient Boosting (Boosting), dituning dengan `GridSearchCV` dan `cv=5`.
5. **Evaluation**: Confusion Matrix, Accuracy, Precision, Recall, dan F1-Score.
6. **Deployment**: contoh prediksi pasien baru dan rekomendasi untuk klinik/puskesmas.

## Isi folder

```
.
├── AFL3_Kelompok4_HeartDisease.ipynb   # notebook utama
├── heart.csv                           # dataset
├── figures/                            # grafik hasil notebook
└── README.md
```

## Cara menjalankan di VS Code

1. Pasang Python 3.9 atau lebih baru, lalu pasang extension **Python** dan **Jupyter** di VS Code.
2. Buka folder proyek ini di VS Code, lalu buka terminal.
3. Buat virtual environment.

   Mac/Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
   Windows:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
4. Pasang library.
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn ipykernel
   ```
5. Pastikan `heart.csv` ada di folder yang sama dengan notebook. Kalau belum ada, jalankan `pip install kagglehub`, lalu:
   ```python
   import os, shutil
   import kagglehub

   path = kagglehub.dataset_download("johnsmith88/heart-disease-dataset")
   shutil.copy(os.path.join(path, "heart.csv"), "heart.csv")
   ```
6. Buka `AFL3_Kelompok4_HeartDisease.ipynb`, pilih kernel `.venv`, lalu klik **Run All**. Grafik otomatis tersimpan di folder `figures/`.

Notebook dites dengan Python 3.9, pandas 2.3.3, scikit-learn 1.6.1, imbalanced-learn 0.12.4, dan seaborn 0.13.2. Angka hasilnya bisa sedikit berbeda di versi lain.

## Keterbatasan

- Data aslinya dari tahun 1988 dan bukan pasien Indonesia, jadi model perlu diuji ulang dengan data lokal sebelum dipakai.
- Kolom `ca` dan `thal` butuh alat rumah sakit yang belum tentu ada di puskesmas.
- Sekitar 46% pasien di data ini sakit. Di puskesmas porsinya kemungkinan lebih kecil, jadi alarm palsu bisa lebih banyak.
