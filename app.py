import streamlit as st
import joblib
import numpy as np

# Kaydettiğimiz en iyi modeli yüklüyoruz
try:
    model = joblib.load('deploy_model.pkl')
except FileNotFoundError:
    st.error("HATA: 'deploy_model.pkl' dosyası bulunamadı! Lütfen bu dosyanın app.py ile aynı klasörde olduğundan emin olun.")
    st.stop()

st.set_page_config(page_title="Reklam Tespit Sistemi", layout="centered")

st.title("Yapay Zeka Destekli Reklam Tespiti")
st.write("Bu uygulama, PCA/ICA ile 20 boyuta indirgenmiş verileri kullanarak tahmin yapar.")
st.markdown("---")

st.subheader("İndirgenmiş 20 Özniteliği Giriniz")
st.info("💡 Jupyter Notebook'tan aldığınız 20 adet ondalıklı sayıyı aralarına virgül koyarak doğrudan aşağıdaki kutuya yapıştırabilirsiniz.")

# Kullanıcıdan değerleri metin kutusu (text_area) ile alma - YUVARLAMA SORUNU BİTTİ
input_data = st.text_area(
    "20 Adet Değer:", 
    placeholder="Örnek: 0.124, -1.456, 2.031, -0.765, 0.450 ...",
    height=100
)

if st.button("Tahmin Et", use_container_width=True):
    # Eğer kutu boşsa uyarı ver
    if not input_data.strip():
        st.warning("Lütfen tahmin için kutuya değerleri giriniz.")
    else:
        try:
            # Girilen metni virgüllerden ayırıp (split), boşlukları temizleyip (strip) float'a (ondalıklı sayı) çeviriyoruz
            features_list = [float(x.strip()) for x in input_data.split(',')]
            
            # Tam olarak 20 değer girilip girilmediğini kontrol et
            if len(features_list) != 20:
                st.error(f"⚠️ Hata: Tam olarak 20 adet değer girmelisiniz. Siz {len(features_list)} değer girdiniz.")
            else:
                # 20 değeri modelin istediği [1 satır, 20 sütun] formatına dönüştür
                features = np.array(features_list).reshape(1, -1)
                
                # Tahmin yap
                prediction = model.predict(features)
                
                st.markdown("---")
                if prediction[0] == 1:
                    st.error("🚨 **Model Tahmini:** Bu içerik bir REKLAMDIR (ad.).")
                else:
                    st.success("✅ **Model Tahmini:** Bu içerik bir reklam DEĞİLDİR (nonad.).")
                
        except ValueError:
            st.error("⚠️ Hata: Girdiğiniz değerler arasında harf veya geçersiz karakterler var. Lütfen sadece sayı ve virgül kullanın.")
        except Exception as e:
            st.warning(f"Beklenmeyen bir hata oluştu: {e}")