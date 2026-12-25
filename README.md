# E-Ticaret Müşteri Yorumlarının Duygu Sınıflandırılması

**Ders:** İleri Veri Madenciliği | **Hazırlayan:** Sayit Can Bulut | **Ders sorumlusu:** Ali Fatih Gündüz

## Araştırma sorusu
Women's E-Commerce Clothing Reviews veri setindeki müşteri yorumlarının üç duygu sınıfına ayrılmasında klasik makine öğrenmesi modelleri ile LSTM mimarisi nasıl bir performans gösterir?

Kaynak: [Kaggle – Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews), nicapotato, CC0. Veri seti gerçek, anonimleştirilmiş İngilizce müşteri yorumlarından oluşur; CSV dosyası pakete eklenmiştir. Bu proje makaledeki duygu sınıflandırmasından esinlenir; canlı yayın veya satış tahmini yapmaz.

## VS Code'da çalıştırma (Windows)
1. Depoyu indir veya klonla. VS Code → **File > Open Folder** ile e-ticaret-duygu-analizi klasörünü aç.
2. Python 3.11 veya 3.12 ve Microsoft Python eklentisi kurulu olmalı. Terminal → New Terminal.
3. Aşağıdaki komutları birer birer çalıştır. Sanal ortamı etkinleştirmeye gerek yok (PowerShell izin hatasından kaçınırız).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Python 3.11 kuruluysa ilk komutu `py -3.11 -m venv .venv` yap. Python Launcher yoksa `python -m venv .venv` kullan. Kurulum internet gerektirir. Model eğitimi CPU üzerinde çalışır; GPU zorunlu değildir.

**Yalnız klasik modeller:** `.\.venv\Scripts\python.exe main.py --skip-lstm` (tam proje için varsayılan tüm modelleri çalıştır).
**Yeni yorum tahmini:** `.\.venv\Scripts\python.exe predict.py "The dress is beautiful and fits perfectly."` 
**VS Code yorumlayıcısı:** Ctrl+Shift+P → Python: Select Interpreter → .venv.

## Yöntem
- Sadece yorum metni model girdisi olarak kullanılır. 1–2 yıldız olumsuz, 3 nötr, 4–5 olumlu etiketine çevrilir. Etiketler puan türevlidir, insan tarafından doğrudan etiketlenmiş duygular değildir.
- Eksik metinler çıkartılır; küçük harf ve boşluk normalizasyonu uygulanır. Çelişkili etiketli tekrarlar çıkarılır, kalan aynı metinler tekilleştirilir. Olumsuzluk sözcükleri korunur.
- Tabakalı ayırma: %70 eğitim, %10 doğrulama, %20 bağımsız test. TF-IDF ve LSTM sözlüğü yalnız eğitim verisine göre öğrenilir. LSTM eğitiminde doğrulama kaybı erken durdurmayı belirler; test kümesi model seçimine verilmez.
- TF-IDF (1–2 kelimeli n-gram) ile Naive Bayes, Logistic Regression, Linear SVM ve Random Forest eğitilir. LSTM için 80 token, 64 boyutlu embedding, 48 LSTM birimi, dropout ve softmax kullanılır. Dengesiz sınıflar için ağırlıklandırma veya eşit öncül kullanılır.
- Bütün modeller aynı test örneklerinde Accuracy, Macro Precision, Macro Recall, Macro F1 ve Weighted F1 ile karşılaştırılır. Çoğunluk sınıfı ayrı referanstır.
- Makro F1 birincil ölçüttür; olumlu sınıf baskın olduğu için tek başına doğruluk yanıltıcı olabilir.
- Tek sabit bölme, yıldızlardan türetilen etiketler, yalnız giyim alanı ve İngilizce yorumlar sınırlılıktır. Sonuçlar nedensellik veya diğer platformlara genellenebilirlik kanıtı değildir.

## Dosyalar
- `main.py`: veri hazırlama, dört klasik model, LSTM çağrısı, değerlendirme
- `lstm_model.py`: LSTM mimarisi ve eğitimi
- `predict.py`: yeni bir yorumun duygu tahmini
- `data/reviews.csv`: orijinal Kaggle verisi
- `results/`: sınıf dağılımı, modellerin sonuçları, karışıklık matrisleri, LSTM eğitim grafiği, sınıf bazlı raporlar
- `models/`: eğitimle kaydedilen modeller
- `SONUCLAR.md`: doğrulanmış deney ve kısa yorum

Bu GitHub deposu eğitilmiş model dosyalarını içermez. Tahmin yapmak ve sonuçları yeniden üretmek için önce main.py dosyasını çalıştır. Joblib dosyalarını yalnız güvenilir kaynaklardan yükleyin. Farklı donanım ve kütüphane sürümlerinde özellikle LSTM sonuçları bir miktar değişebilir.

## Sunumda özellikle anlatılacaklar
Araştırma sorusu, etiketleme yaklaşımı, veri sızıntısının önlenmesi, TF-IDF ile embedding arasındaki fark, LSTM kapıları ve Softmax, Macro-F1'in seçilmesi, sonuç ve sınırlılıklar.
