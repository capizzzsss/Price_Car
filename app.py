import streamlit as st
import pandas as pd
import joblib

# Config
MODEL_FILE = "model_car_price.pkl"
CSV_FILE = "CarPrice_Assignment.csv"  # optional: used only to populate dropdowns
USD_TO_IDR = 16000

st.set_page_config(page_title="Prediksi Harga Mobil", layout="wide")

# Load model
try:
    model = joblib.load(MODEL_FILE)
except Exception as e:
    st.error(f"Model '{MODEL_FILE}' tidak ditemukan atau gagal dimuat. Jalankan training terlebih dahulu.")
    st.stop()

# Attempt to load CSV to get lists, fallback to defaults
try:
    df_all = pd.read_csv(CSV_FILE)
    df_all["CarName"] = df_all["CarName"].astype(str)
    df_all["CarBrand"] = df_all["CarName"].apply(lambda s: s.split()[0].title() if isinstance(s, str) and s.strip() else "Unknown")
    df_all["CarModel"] = df_all["CarName"].apply(lambda s: " ".join(s.split()[1:]).title() if isinstance(s, str) and len(s.split())>1 else "Unknown")
    brands = sorted(df_all["CarBrand"].unique().tolist())
    models = sorted(df_all["CarModel"].unique().tolist())
except Exception:
    brands = ["Toyota","Honda","Bmw","Audi","Mercedes","Nissan","Hyundai"]
    models = ["Standard","Unknown"]

# Minimal style safe for dark/light
st.markdown("""
<style>
.page-title {font-size:28px; font-weight:600; text-align:center; margin-bottom:6px;}
.page-sub {text-align:center; color:var(--foreground); margin-bottom:12px;}
.result-box {padding:14px; border-radius:8px; text-align:center; font-weight:700; font-size:22px; border:1px solid rgba(100,100,100,0.12); margin-top:10px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="page-title">Prediksi Harga Mobil</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Pilih brand & model (otomatis dari CSV jika ada), lalu masukkan beberapa fitur</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    brand = st.selectbox("Brand Mobil", brands)
    model_choice = st.selectbox("Model Mobil", ["(Select)"] + models + ["Other"])
    if model_choice == "Other" or model_choice == "(Select)":
        model_text = st.text_input("Ketik model mobil (jika tidak ada)")
        model_name = model_text.strip().title() if model_text.strip() != "" else "Unknown"
    else:
        model_name = model_choice
    # optional year (not used by model but kept for UX)
    year = st.number_input("Tahun Produksi (opsional)", min_value=1980, max_value=2025, value=2015, step=1)

with col2:
    wheelbase = st.number_input("Wheelbase", 80.0, 140.0, 100.0)
    carlength = st.number_input("Car Length", 130.0, 220.0, 160.0)
    carwidth = st.number_input("Car Width", 60.0, 90.0, 66.0)
    curbweight = st.number_input("Curb Weight", 1000, 5000, 2500)
    enginesize = st.number_input("Engine Size (cc)", 50, 500, 150)
    horsepower = st.number_input("Horsepower", 40, 400, 120)

if st.button("Prediksi Harga"):
    input_df = pd.DataFrame([{
        "CarBrand": brand,
        "wheelbase": wheelbase,
        "carlength": carlength,
        "carwidth": carwidth,
        "curbweight": curbweight,
        "enginesize": enginesize,
        "horsepower": horsepower
    }])
    try:
        pred_usd = model.predict(input_df)[0]
        pred_idr = pred_usd * USD_TO_IDR
        st.markdown(f'<div class="result-box">Perkiraan Harga: Rp {pred_idr:,.0f}</div>', unsafe_allow_html=True)
    except Exception as e:
        st.error("Terjadi kesalahan saat prediksi. Pastikan model dilatih dengan fitur yang sama.")
        st.exception(e)

st.markdown("<div style='text-align:center; color:gray; margin-top:10px'>Model: RandomForest (pipeline). Fitur: CarBrand + 6 numerik.</div>", unsafe_allow_html=True)
