# Prediksi Kekuatan Tekan Beton — Streamlit

Aplikasi deployment model regresi **Concrete Compressive Strength** (UCI Machine Learning Repository).

## Isi Repository

- `app.py` — aplikasi Streamlit (8 input, validasi, error handling, informasi model, visualisasi)
- `model_concrete_pipeline.pkl` — pipeline `StandardScaler + RandomForestRegressor`
- `requirements.txt` — dependensi deployment
- `concrete_data.csv` — dataset Concrete Compressive Strength (1.030 baris)
- `Tugas_Praktikum_Modul10.ipynb` — notebook pelatihan, evaluasi, dan serialisasi model
- `README.md` — deskripsi proyek

## Model

- Algoritma: `RandomForestRegressor` (300 estimator) dalam pipeline `StandardScaler`
- Dataset: Concrete Compressive Strength UCI, 1.005 baris setelah 25 duplikat dihapus
- Fitur: Cement, BlastFurnaceSlag, FlyAsh, Water, Superplasticizer, CoarseAggregate, FineAggregate, Age
- Target: Strength (MPa)
- Evaluasi data uji: MAE 3,4617; RMSE 5,1197; R² 0,9121

## Menjalankan Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment Streamlit Community Cloud

- Repository: `Apitod/Data-Mining-10-Concrete-Streamlit`
- Branch: `main`
- Main file path: `app.py`

## Author

Razan Muhammad Dhirgham Aswani — NIM 60900124037 — Kelas B
