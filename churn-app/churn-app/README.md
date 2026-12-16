# Prediksi Churn Pelanggan Telekomunikasi

Tugas Besar Machine Learning Part 3 — Ananda Reza Fahlevi (202343501563), UNINDRA.

Aplikasi web (Streamlit) untuk memprediksi apakah pelanggan telekomunikasi akan *churn*,
memakai model **Gradient Boosting** hasil Tugas Besar Part 2 (CRISP-DM, dataset Telco Customer Churn).
Model (`model.pth`) berisi pipeline preprocessing (imputasi, scaling, one-hot) + classifier.

## Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Struktur
- `app.py` — antarmuka (form input) dan prediksi
- `model.pth` — model hasil training dari Google Colab
- `export_model_colab.py` — sel Colab untuk mengekspor model
- `requirements.txt` — dependensi (scikit-learn 1.6.1 sesuai versi Colab)

## Hasil model (data uji)
Recall churn 0,799 · F1 0,618 · ROC-AUC 0,844
