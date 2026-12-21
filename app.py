import joblib
import pandas as pd
import streamlit as st

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Kekuatan Tekan Beton",
    page_icon="🧱",
    layout="centered",
)

MODEL_PATH = "model_concrete_pipeline.pkl"
FITUR = [
    "Cement",
    "BlastFurnaceSlag",
    "FlyAsh",
    "Water",
    "Superplasticizer",
    "CoarseAggregate",
    "FineAggregate",
    "Age",
]
RENTANG_LATIH = {
    "Cement": (102.0, 540.0),
    "BlastFurnaceSlag": (0.0, 359.4),
    "FlyAsh": (0.0, 200.1),
    "Water": (121.75, 246.9),
    "Superplasticizer": (0.0, 32.2),
    "CoarseAggregate": (801.0, 1134.3),
    "FineAggregate": (594.0, 992.6),
    "Age": (1.0, 365.0),
}
METRIK = {
    "MAE": 3.4617,
    "RMSE": 5.1197,
    "R2": 0.9121,
}
IMPORTANCE = {
    "Age": 0.356041,
    "Cement": 0.307048,
    "Water": 0.089153,
    "Superplasticizer": 0.084981,
    "BlastFurnaceSlag": 0.075507,
    "FineAggregate": 0.043931,
    "CoarseAggregate": 0.02656,
    "FlyAsh": 0.01678,
}


@st.cache_resource
def muat_model(path):
    return joblib.load(path)


try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

st.title("🧱 Prediksi Kekuatan Tekan Beton")
st.write(
    "Masukkan komposisi campuran beton per meter kubik dan umur beton "
    "untuk memprediksi kekuatan tekan (MPa)."
)

col1, col2 = st.columns(2)
with col1:
    cement = st.number_input("Cement (kg/m³)", 0.0, 1000.0, 350.0, step=1.0)
    slag = st.number_input("Blast Furnace Slag (kg/m³)", 0.0, 1000.0, 100.0, step=1.0)
    fly_ash = st.number_input("Fly Ash (kg/m³)", 0.0, 1000.0, 0.0, step=1.0)
    water = st.number_input("Water (kg/m³)", 0.0, 500.0, 180.0, step=1.0)
with col2:
    superplasticizer = st.number_input("Superplasticizer (kg/m³)", 0.0, 200.0, 8.0, step=0.5)
    coarse = st.number_input("Coarse Aggregate (kg/m³)", 0.0, 2000.0, 1000.0, step=1.0)
    fine = st.number_input("Fine Aggregate (kg/m³)", 0.0, 2000.0, 700.0, step=1.0)
    age = st.number_input("Age (hari)", 0.0, 365.0, 28.0, step=1.0)

if st.button("Prediksi Kekuatan Tekan"):
    nilai = {
        "Cement": cement,
        "BlastFurnaceSlag": slag,
        "FlyAsh": fly_ash,
        "Water": water,
        "Superplasticizer": superplasticizer,
        "CoarseAggregate": coarse,
        "FineAggregate": fine,
        "Age": age,
    }

    if all(v == 0 for v in nilai.values()) or cement == 0 or water == 0:
        st.error("Cement dan Water harus lebih dari 0. Isi komposisi campuran dengan benar.")
    else:
        luar = [
            f
            for f, (bawah, atas) in RENTANG_LATIH.items()
            if not bawah <= nilai[f] <= atas
        ]
        if luar:
            st.warning(
                "Nilai " + ", ".join(luar) + " berada di luar rentang data latih. "
                "Prediksi kurang reliable (ekstrapolasi)."
            )

        try:
            data = pd.DataFrame([nilai], columns=FITUR)
            hasil = float(model.predict(data)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            st.subheader("Hasil Prediksi")
            st.metric("Kekuatan Tekan Beton", f"{hasil:.2f} MPa")
            st.caption(
                "Hasil merupakan estimasi model Random Forest berdasarkan pola data latih."
            )

st.divider()
st.subheader("Informasi Model")
m1, m2, m3 = st.columns(3)
m1.metric("MAE", f"{METRIK['MAE']:.4f}")
m2.metric("RMSE", f"{METRIK['RMSE']:.4f}")
m3.metric("R²", f"{METRIK['R2']:.4f}")
st.write(
    "Algoritma: RandomForestRegressor (300 estimator) dalam pipeline StandardScaler. "
    "Dataset: Concrete Compressive Strength UCI, 1.005 baris setelah pembersihan duplikat, "
    "8 fitur numerik."
)
st.bar_chart(pd.DataFrame({"Feature Importance": IMPORTANCE}))
