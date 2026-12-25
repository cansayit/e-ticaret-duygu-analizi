# Deney sonuçları
**Araştırma sorusu:** E-ticaret müşteri yorumlarında klasik makine öğrenmesi ile LSTM'nin üç sınıflı duygu tahmini performansı nasıl farklılaşır?

## Veri ve deney
- Ham veri: 23.486 kayıt; 845 eksik yorum çıkarıldı, 7 tekrarlı metin temizlendi; 22.634 örnek kaldı.
- Olumsuz: 2.369; nötr: 2.823; olumlu: 17.442 (dengesiz sınıflar).
- Eğitim 15.843; doğrulama 2.264; bağımsız test 4.527.
- Puanlar yalnızca hedef etiketi oluşturmak için kullanıldı; modelin girdisi İngilizce yorum metnidir.

## Ortak test kümesindeki ölçümler
| Model | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Weighted F1 (%) |
|---|---:|---:|---:|---:|---:|
| Naive Bayes | 81,56 | 64,16 | 64,83 | 63,86 | 82,38 |
| Logistic Regression | 79,13 | 60,24 | 65,22 | 62,12 | 80,73 |
| SVM | 81,33 | 61,34 | 60,23 | 60,76 | 81,04 |
| LSTM | 76,34 | 55,96 | 62,40 | 58,20 | 78,23 |
| Random Forest | 81,11 | 61,11 | 55,06 | 57,41 | 79,55 |
| Çoğunluk (referans) | 77,05 | 25,68 | 33,33 | 29,01 | 67,06 |

## Yorum
Naive Bayes, bu özel deneyde en yüksek doğruluk ve Macro F1 değerini verdi. Klasik yöntemlerin güçlü olması, model karmaşıklığının tek başına başarı sağlamadığını gösterir. LSTM'nin doğruluğu çoğunluk referansının biraz altında olsa da Macro F1'i belirgin biçimde yüksektir; bu, azınlık sınıflarında daha anlamlı performans sergilediğini gösterir. LSTM'nin doğrulama kaybı 3. epoch'ta en düşüktür ve erken durdurma en iyi ağırlıkları geri yüklemiştir. Nötr ve olumsuz yorumlar arasındaki belirsizlik ile puanların gerçek duyguya vekil olması önemli sınırlılıklardır.

Bu sonuçlar **tek sabit bölme ve belirli model ayarları** içindir. Algoritmaların evrensel üstünlüğünü göstermez. Daha kapsamlı bir deneyde farklı rastgele bölmeler, hiperparametre ayarı ve insan etiketli veri incelenebilir. Makalenin canlı yayın satış tahminini tekrar etmedik; duygu sınıflandırması fikrinden esinlenerek ayrı bir proje yaptık.

## Görseller
![Sınıf dağılımı](results/sentiment_distribution.png)
![Model karşılaştırması](results/model_comparison.png)
![Karışıklık matrisleri](results/confusion_matrices.png)
![LSTM eğitimi](results/lstm_training.png)

## Kaynak
https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews

Deney Windows / VS Code ortamında Python 3.12.3 ile çalıştırılmıştır. Sonuçlar yerel çalıştırmadan elde edilmiş ve tahmin komutu doğrulanmıştır. Başka ortamlarda LSTM metrikleri farklılaşabilir.
