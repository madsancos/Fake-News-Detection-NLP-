import streamlit as st
import tensorflow as tf
import pandas as pd
import numpy as np
import re
import pickle
import matplotlib.pyplot as plt

# -------------------------------------------------
# SAYFA AYARLARI
# -------------------------------------------------
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide"
)

st.title("📰 Fake News Detection System")
st.markdown("Yapay zeka destekli haber doğrulama sistemi ile haber metinlerini analiz edin.")

# -------------------------------------------------
# MODEL VE TF-IDF YÜKLEME
# -------------------------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("fake_news_model.keras")

@st.cache_resource
def load_vectorizer():
    with open("tfidf_vectorizer.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()
tfidf = load_vectorizer()

# -------------------------------------------------
# METİN TEMİZLEME VE TAHMİN FONKSİYONU
# -------------------------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

def predict_news(news_text):
    cleaned = clean_text(news_text)
    vectorized = tfidf.transform([cleaned])
    dense_vec = vectorized.toarray().astype('float32')
    
    # Modelin eğitim aşamasındaki beklediği sabit özellik sayısı
    EXPECTED_FEATURES = 64263 
    
    current_features = dense_vec.shape[1]
    
    # Hata önleme: Boyut eşitleme (Padding veya Cropping)
    if current_features < EXPECTED_FEATURES:
        padding = np.zeros((1, EXPECTED_FEATURES - current_features), dtype='float32')
        dense_vec = np.hstack((dense_vec, padding))
    elif current_features > EXPECTED_FEATURES:
        dense_vec = dense_vec[:, :EXPECTED_FEATURES]
        
    prediction_prob = model.predict(dense_vec)[0][0]
    prediction = 1 if prediction_prob > 0.5 else 0
    return prediction, prediction_prob

# -------------------------------------------------
# SIDEBAR VE ARAYÜZ MANTIĞI (Aynı)
# -------------------------------------------------
st.sidebar.header("⚙️ Menü")
app_mode = st.sidebar.selectbox("Bölüm Seçin", ["Haber Tahmini", "Toplu CSV Analizi", "Model Bilgileri"])

if app_mode == "Haber Tahmini":
    st.subheader("Tek Haber Analizi")
    user_input = st.text_area("Analiz edilecek haber metnini girin:", height=250)

    if st.button("Tahmin Et"):
        if user_input.strip() == "":
            st.warning("Lütfen bir haber metni girin.")
        else:
            pred, prob = predict_news(user_input)
            if pred == 1:
                st.success(f"✅ Sonuç: GERÇEK HABER (Güven Skoru: %{prob*100:.2f})")
            else:
                st.error(f"❌ Sonuç: SAHTE HABER (Güven Skoru: %{(1-prob)*100:.2f})")
            st.progress(float(prob if pred == 1 else 1-prob))

elif app_mode == "Toplu CSV Analizi":
    st.subheader("CSV Dosyası ile Toplu Haber Analizi")
    uploaded_file = st.file_uploader("CSV dosyanızı yükleyin", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        if "text" not in df.columns:
            st.error("CSV dosyasında 'text' sütunu bulunamadı.")
        else:
            st.write("### Veri Önizleme")
            st.dataframe(df.head())
            predictions, confidences = [], []
            for text in df["text"]:
                pred, prob = predict_news(str(text))
                predictions.append("TRUE" if pred == 1 else "FAKE")
                confidences.append(prob)
            df["Prediction"] = predictions
            df["Confidence"] = confidences
            st.write("### Tahmin Sonuçları")
            st.dataframe(df)
            
            # İndirme butonu
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("Sonuçları İndir", csv, "fake_news_predictions.csv", "text/csv")

elif app_mode == "Model Bilgileri":
    st.subheader("Model Teknik Bilgileri")
    st.info("Bu model sahte haber tespiti için optimize edilmiştir.")

st.markdown("---")
st.caption("**Serdar ÖNAL** İnşaat Mühendisi | Yapay Zeka & Veri Bilimi Uygulayıcısı")