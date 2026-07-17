import pandas as pd
import numpy as np

# XPT dosyasını oku (Temizleme/Filtreleme Yapılmayacak)
try:
    df = pd.read_sas("TRIGLY_L.XPT", format="xport")
except FileNotFoundError:
    print("HATA: 'TRIGLY_L.XPT' dosyası bulunamadı. Lütfen dosya yolunu kontrol edin.")
    # Eğer dosya bulunamazsa programı burada sonlandır
    exit()

# --- Görüntüleme Ayarları ---
# Tüm sütunların ve daha fazla satırın görünmesini sağlamak için ayarları değiştirin
pd.set_option('display.max_columns', None)  # Tüm sütunları göster
pd.set_option('display.max_rows', 100)      # Maksimum 100 satır göster (isteğe bağlı)
pd.set_option('display.width', 1000)       # Konsol genişliğini artır (daha geniş çıktı için)

# --- İstenen Çıktılar ---

# İlk 10 satırı tüm sütunlarla birlikte göster (Filtresiz)
print("### Tüm Sütunlar Görünür Hale Getirildi (İlk 10 Satır)")
print(df.head(10))

# Temizlenmiş (aslında temizlenmemiş) DataFrame'in ilk 10 satırını göster
# NOT: İki çıktı aynı olacaktır çünkü temizleme yapılmadı.
print("\n### DataFrame'in İlk 10 Satırı (Temizleme yapılmadı)")
print(df.head(10))

# Sayısal Sütunların Özet İstatistiklerini Göster (Filtresiz)
print("\n### Sayısal Verilerin Özet İstatistikleri (describe())")
# Sadece sayısal sütunları dahil etmek için include=np.number kullanılır.
print(df.select_dtypes(include=np.number).describe())

# Kayıp Değerlerin Özeti (Filtresiz)
print("\n### Kayıp Değer Sayıları (NaN Kontrolü)")
# object (metin) türündeki sütunlarda NaN'lar yerine hatalı kodlar (örn. 'Şub.31') bulunabilir.
print(df.isnull().sum())