# Sahte Haber Tespit Projesi (Fake News Detection)

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-DeepLearning-orange.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-NLP-yellow.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-WebApp-red.svg)
![Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)

## Proje Genel Bakış
Bu proje, haber metinlerinin **SAHTE (FAKE)** mi yoksa **GERÇEK (TRUE)** mi olduğunu tespit etmek amacıyla Doğal Dil İşleme (NLP) ve Derin Öğrenme tekniklerini kullanan bir yapay zeka uygulamasıdır.

## Özellikler
- Metin ön işleme (Text preprocessing)
- TF-IDF vektörleştirme
- Derin öğrenme (Neural Network) sınıflandırması
- Performans görselleştirme
- Karmaşıklık matrisi (Confusion matrix) analizi
- WordCloud (Kelime bulutu) analizi
- Model kaydetme ve yeniden yükleme

## Kullanılan Teknolojiler
- **Python**
- **Pandas & NumPy** (Veri manipülasyonu)
- **Scikit-learn** (TF-IDF & Önişleme)
- **TensorFlow/Keras** (Derin öğrenme modeli)
- **Matplotlib & Seaborn** (Görselleştirme)
- **WordCloud** (Kelime analizi)

## Veri Seti
Proje, Kaggle üzerinden erişilebilen Fake.csv ve True.csv veri setleri kullanılarak eğitilmiştir. Projeyi çalıştırmak için veri setlerini ilgili kaynaktan indirip proje ana dizinine yerleştirmeniz gerekmektedir.

## Kurulum
Projeyi yerel bilgisayarınızda çalıştırmak için gerekli kütüphaneleri yükleyin:

## Projeyi Çalıştırma
```bash
python fake_news_detection.py

pip install pandas numpy scikit-learn tensorflow matplotlib seaborn wordcloud
```

## Model Mimarisi
Model, aşağıda belirtilen katman yapısına sahip bir Derin Öğrenme modeli ile eğitilmiştir:

- Dense Layer: 128 birim, ReLU aktivasyon

- Dropout: 0.3

- Dense Layer: 64 birim, ReLU aktivasyon

- Output Layer: 1 birim, Sigmoid aktivasyon

## Gelecek İyileştirmeler
- LSTM: Uzun süreli bağımlılıkları öğrenmek için LSTM katmanlarının eklenmesi.

- BERT: Transformer tabanlı modeller ile performansın artırılması.

- Streamlit: Projenin interaktif bir web arayüzü ile yayınlanması.


---
**Hazırlayan:** Serdar ÖNAL  
**Ünvan:** İnşaat Mühendisi & Yapay Zeka Geliştiricisi  
**Tarih:** 18 Nisan 2026


