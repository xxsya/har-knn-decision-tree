# Human Activity Recognition: k-NN vs Decision Tree

Klasifikasi 6 aktivitas manusia dari data sensor akselerometer dan giroskop smartphone, membandingkan **k-NN** dan **Decision Tree** lengkap dengan EDA, preprocessing, dan hyperparameter tuning.

Tugas UTS Machine Learning, Mekatronika dan Kecerdasan Buatan, Universitas Pendidikan Indonesia.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xxsya/har-knn-decision-tree/blob/main/notebooks/har-knn-decision-tree.ipynb)

## Tujuan

Mengenali aktivitas pengguna (`LAYING`, `SITTING`, `STANDING`, `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`) dari 561 fitur sinyal sensor, lalu membandingkan performa dan efisiensi dua algoritma klasifikasi.

## Dataset

Human Activity Recognition Using Smartphones (UCI Machine Learning Repository / Kaggle).

- Sumber: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
- Data uji: 2.947 baris, 563 kolom
- Dataset tidak disertakan di repo ini. Unduh `train.csv` dan `test.csv`, lalu taruh di folder `data/`.

## Alur Proyek

1. **EDA**: distribusi fitur (histogram, boxplot), scatter plot dan pairplot sensor, mutual information
2. **Preprocessing**: pengecekan missing value dan duplikat, pengelompokan target, SMOTE untuk menyeimbangkan kelas, StandardScaler
3. **Modeling**: k-NN dan Decision Tree, masing-masing dengan dan tanpa scaling
4. **Tuning**: GridSearchCV dengan metrik F1-macro
5. **Evaluasi**: confusion matrix, classification report, visualisasi pohon keputusan, dan aturan keputusan hasil pohon

## Hasil

Parameter terbaik hasil Grid Search: k-NN dengan `n_neighbors = 15`, Decision Tree dengan `criterion = entropy` dan `max_depth = None`.

| Model | Accuracy | Precision | Recall | F1-Score | Training Time (s) | Inference per 1k (s) |
|---|---|---|---|---|---|---|
| k-NN (Unscaled) | 0.9046 | 0.9106 | 0.8996 | 0.9014 | 0.0364 | 0.4166 |
| k-NN (Scaled) | 0.8890 | 0.9012 | 0.8831 | 0.8854 | 0.0236 | 0.3572 |
| Decision Tree (Unscaled) | 0.8595 | 0.8582 | 0.8560 | 0.8557 | 7.3131 | 0.0044 |
| Decision Tree (Scaled) | 0.8595 | 0.8582 | 0.8560 | 0.8557 | 9.1991 | 0.0011 |

**Temuan utama**
- k-NN memberi akurasi tertinggi, tetapi inferensinya jauh lebih lambat daripada Decision Tree.
- Decision Tree tidak terpengaruh scaling, sedangkan k-NN berubah hasilnya.
- Decision Tree menghasilkan aturan yang mudah dibaca, misalnya berbasis `tGravityAcc-mean()-Y` dan `tBodyGyro-mean()-X`.

## Visualisasi

<!-- Simpan screenshot hasil notebook ke folder images/, lalu hapus tanda komentar -->
<!-- ![Confusion Matrix k-NN](images/confusion_matrix_knn.png) -->
<!-- ![Decision Tree](images/decision_tree.png) -->

## Cara Menjalankan

```bash
git clone https://github.com/USERNAME/NAMA-REPO.git
cd NAMA-REPO
pip install -r requirements.txt
jupyter notebook notebooks/uts_ml_har_classification.ipynb
```

## Struktur Repo

```
├── notebooks/   # notebook utama
├── data/        # taruh train.csv dan test.csv di sini (tidak di-commit)
├── images/      # gambar hasil untuk README
├── requirements.txt
└── README.md
```

## Penulis

**Achmad Rasya Adiwidjaya**
Mekatronika dan Kecerdasan Buatan, Universitas Pendidikan Indonesia
