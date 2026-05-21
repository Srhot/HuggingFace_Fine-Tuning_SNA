# HuggingFace Fine-Tuning SNA

Bu proje, Hugging Face Hub ekosistemindeki AI modellerinin "fine-tuning" ilişkilerini sosyal ağ analizi (SNA) ile incelemeyi amaçlar.

## İçerik

- `HuggingFace_Model_SNA.ipynb`: Projenin ana Jupyter defteri. Veriyi yükler, graf analizi yapar, merkezilik metriklerini hesaplar, topluluk tespiti ve kırılganlık analizlerini gerçekleştirir.
- `HuggingFace_SNA_Rapor.md`: Projenin kapsamlı raporu. Analiz, bulgular ve sonuçları anlatır.
- `edges.csv`: Modeller arası fine-tuning ilişkilerini temsil eden kenar listesi.
- `nodes.csv`: Düğümler (modeller) ve bunlara ait temel meta veriler.
- `hf_model_agi.gexf`: Gephi ve diğer ağ görselleştirme araçları için dışa aktarılmış ağ verisi.
- `*.png`: Merkezilik, organizasyon analizi, kırılganlık analizi, derece dağılımı ve öncelikli ağ görselleri.

## Proje Özeti

- Hugging Face Hub API'sinden çekilen modeller ve `base_model` ilişkileri kullanılarak yönlü bir ağ inşa edildi.
- Ağ yapısı üzerinden merkezilik (in-degree, PageRank, betweenness, eigenvector, closeness), topluluk tespiti ve kırılganlık analizi yapıldı.
- Qwen ve Google modellerinin ağda merkezi rollere sahip olduğu, `sentence-transformers` ailesinin de yüksek toplam indirme sayısına ulaştığı belirlendi.
- Topluluk analizi sonucunda ağın son derece parçalı olduğu ve yüksek modülarite (`0.9947`) içerdiği gözlendi.
- Hedefli model çıkarma senaryoları, rastgele çıkarma ile karşılaştırılarak ağın dayanıklılığı değerlendirildi.

## Kullanılan Yöntemler

- Python 3.x
- Pandas, NumPy, NetworkX
- Matplotlib, Seaborn
- python-louvain veya `community` paketi
- Hugging Face Hub API

## Dikkat Edilmesi Gerekenler

- Proje, Hugging Face Hub verisinin belirli bir kesiti üzerinden analiz yapmaktadır.
- `nodes.csv` ve `edges.csv` dosyaları ağın temel yapı taşlarıdır.
- `hf_model_agi.gexf` dosyası ağ görselleştirmeleri için kullanılabilir.

## Kurulum Önerisi

1. Bir Python ortamı oluşturun.
2. Gerekli paketleri yükleyin:

```bash
pip install pandas numpy networkx matplotlib seaborn python-louvain huggingface_hub
```

3. `HuggingFace_Model_SNA.ipynb` dosyasını açıp çalıştırın.

## Lisans

Bu proje, eğitim amaçlı ve analiz çalışması olarak hazırlanmıştır.
