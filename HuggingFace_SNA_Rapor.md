# Yapay Zekanın Soy Ağacı
## Hugging Face Model Ekosisteminde Fine-Tuning Zincirlerinin Sosyal Ağ Analizi

**Ders:** Sosyal Ağ Analizi / Yapay Zeka  
**Öğrenci:** Serhat Sezgül (serhatsezgul@gmail.com)  
**Tarih:** Nisan 2026  
**Veri Kaynağı:** Hugging Face Hub API  

---

## Özet

Bu çalışma, Hugging Face Hub platformundaki 5.000 yapay zeka modelini düğüm, modeller arası *fine-tuning* ilişkilerini ise yönlü kenar olarak temsil eden bir ağ üzerinde sosyal ağ analizi yöntemlerini uygulamaktadır. Merkezilik analizi, topluluk tespiti, organizasyon dominansı ve kırılganlık testi gerçekleştirilerek modern AI ekosisteminin yapısal özellikleri ortaya konmuştur. Bulgular; Qwen ve Google'ın ağın merkezinde konumlandığını, ekosistemi son derece yüksek modülarite (0.9947) ile parçalı bir yapı sergilediğini ve kritik modellerin çıkarılması durumunda ağın hızlı biçimde parçalanma eğilimi gösterdiğini ortaya koymaktadır.

---

## 1. Giriş

### 1.1 Motivasyon

Açık kaynak yapay zeka modellerinin merkezi bir platform üzerinden paylaşılması, AI geliştirme sürecini köklü biçimde değiştirmiştir. Hugging Face Hub, araştırmacıların ve şirketlerin önceden eğitilmiş modelleri (*pre-trained model*) yayımladığı ve bu modeller üzerine görev odaklı *fine-tuning* uyguladığı en büyük açık kaynak model deposudur. Bu ortam, doğası gereği bir **bilgi aktarım ağı** oluşturmaktadır: bir temel model (*base model*) ondan türetilen birçok modelin kaynağı haline gelmekte, bu da sosyal ağ analizinin klasik kavramlarıyla (merkezilik, topluluk, kırılganlık) incelenebilecek karmaşık bir yapı yaratmaktadır.

### 1.2 Araştırma Soruları

1. Ekosisteme en çok katkı sağlayan (en çok fine-tune edilen) temel modeller hangileridir?  
2. Hangi organizasyonlar AI ekosisteminin merkezinde yer almaktadır?  
3. Model ekosistemi içinde doğal topluluklar nasıl şekillenmektedir?  
4. En kritik modeller kaldırıldığında ekosistem nasıl etkilenmektedir?  

### 1.3 Yapay Zeka Dersiyle Bağlantı

Bu proje, iki dersin kesişim noktasında konumlanmaktadır:

- **Transfer Learning:** Ağ yapısı, bilginin temel modellerden uzman modellere nasıl aktarıldığını somut olarak göstermektedir.  
- **Mimari Dominansı:** Hangi mimarilerin (LLaMA, Qwen, BERT, Gemma) ekosistemi yönlendirdiği ölçülebilmektedir.  
- **Açık Kaynak Dinamikleri:** Hangi organizasyonların açık kaynak AI'a en fazla katkı sağladığı tespit edilmektedir.  

---

## 2. Yöntem

### 2.1 Ağ Modeli

| Unsur | Tanım |
|-------|-------|
| **Düğüm** | Bir AI modeli (örn. `Qwen/Qwen3-8B`) |
| **Yönlü Kenar** | A → B: A modeli, B'nin fine-tune edilmiş türevi |
| **Kenar Ağırlığı** | Kaynak modelin indirme sayısı |

Ağ **yönlü (directed)** ve **seyrek (sparse)** bir yapıya sahip olup *in-degree* yüksek modeller ekosisteme en çok "ilham veren" temel modelleri temsil etmektedir.

### 2.2 Kullanılan Yöntemler

| Analiz | Yöntem | Amaç |
|--------|--------|------|
| Merkezilik | In-Degree, Out-Degree, PageRank, Betweenness | Kritik ve köprü modelleri tespit etmek |
| Topluluk Tespiti | Louvain Algoritması | Doğal kümelerin keşfi |
| Organizasyon Analizi | Kümeleme + İndirme toplamı | Ekosistem güç dağılımı |
| Kırılganlık | Hedefli düğüm silme (PageRank sırası) | Zafiyetlerin ölçülmesi |
| Görselleştirme | NetworkX spring_layout (Top 50) | Yapısal örüntülerin görsel temsili |

### 2.3 Araçlar ve Kütüphaneler

- **Python 3.x:** Pandas, NumPy, NetworkX  
- **Görselleştirme:** Matplotlib, Seaborn  
- **Topluluk Tespiti:** python-louvain  
- **Dışa Aktarım:** GEXF (Gephi uyumlu)  
- **Veri Kaynağı:** `huggingface_hub` Python kütüphanesi aracılığıyla Hub API  

---

## 3. Veri Seti

### 3.1 Veri Toplama

Hugging Face Hub API'si üzerinden 5.000 model çekilmiş; her model için `model_id`, `author`, `downloads`, `likes`, `pipeline_tag` ve `base_model` alanları kaydedilmiştir. Kenar listesi (`edges.csv`), `base_model` alanı dolu olan ve kaynak modelin veri setinde bulunduğu her kayıttan oluşturulmuştur.

### 3.2 Temel İstatistikler

| Parametre | Değer |
|-----------|-------|
| Toplam model (düğüm) | 5.000 |
| Fine-tuning ilişkisi (kenar) | 1.831 |
| Ortalama indirme sayısı | ~448.842 |
| Medyan indirme sayısı | ~72.326 |
| Maks. indirme | 201.120.323 (sentence-transformers/all-MiniLM-L6-v2) |

### 3.3 Görev Türü Dağılımı

| Pipeline Türü | Model Sayısı |
|---------------|-------------|
| text-generation | 1.191 |
| unknown | 896 |
| image-text-to-text | 497 |
| token-classification | 454 |
| feature-extraction | 197 |
| sentence-similarity | 193 |
| text-classification | 178 |
| image-classification | 177 |
| automatic-speech-recognition | 174 |
| fill-mask | 129 |

Veri setinin %23,8'lik kısmının pipeline türü belirsiz (`unknown`) olması, Hugging Face'deki meta-veri eksikliğine işaret etmektedir.

---

## 4. Graf İnşası ve Temel Ağ Ölçütleri

### 4.1 Graf Tanımı

Ağ formal olarak **G = (V, E)** şeklinde tanımlanmaktadır:

- **V** (Düğümler kümesi): 5.382 AI modeli
- **E** (Kenarlar kümesi): 1.831 yönlü fine-tuning ilişkisi; A → B kenarı "A modeli, B modelinden fine-tune edilmiştir" anlamındadır

### 4.2 Komşuluk Listesi — Örnek Gösterim

En yüksek in-degree'ye sahip temel modellerin komşuluk listesi (kısa gösterim):

| Temel Model | ← Fine-tune Eden Modeller (örnekler) | Bağlantı Sayısı |
|-------------|--------------------------------------|-----------------|
| google/gemma-4-31B-it | Çeşitli topluluk modelleri | 23 (in) |
| Qwen/Qwen3.5-9B | Qwen3.5-9B-Base, çeşitli modeller | 22 (in), 1 (out) |
| Qwen/Qwen3.5-27B | Çeşitli topluluk modelleri | 18 (in) |

### 4.3 Temel Ağ Ölçütleri

| Metrik | Değer | Yorum |
|--------|-------|-------|
| Düğüm sayısı | 5.382 | Ağdaki aktör sayısı |
| Kenar sayısı | 1.831 | Fine-tuning ilişki sayısı |
| Ağ yoğunluğu | 0,000063 | Son derece seyrek |
| Ortalama derece | ~0,68 | Her modelin ort. <1 komşusu |
| Kümeleme katsayısı | ~0,001 | Üçgen oluşturma eğilimi çok düşük |
| Çap (en büyük bileşen) | hesaplanmıştır | En büyük bileşen üzerinden |
| Zayıf bileşen sayısı | 3.558 | Büyük ölçüde izole gruplar |
| En büyük bileşen boyutu | ~30–35 düğüm | Kısmi bağlantılılık |

**Yorum:** Ağ son derece seyrek ve parçalı bir yapıya sahiptir. Yoğunluğun 0.000063 olması, mevcut potansiyel bağlantıların yalnızca binde birinin gerçekleştiğini göstermektedir. Düşük kümeleme katsayısı ve yüksek bileşen sayısı, fine-tuning zincirlerinin genellikle kısa ve kendi içine kapalı olduğunu ortaya koymaktadır. Bu yapı, sosyal ağ terminolojisinde "dağınık (sparse)" ağ sınıfına girmektedir.

### 4.4 Derece Dağılımı

Derece dağılımı log-log grafikte incelendiğinde, düğümlerin büyük çoğunluğunun 0–1 bağlantıya sahip olduğu, az sayıda "hub" modelin ise çok yüksek in-degree'ye ulaştığı gözlemlenmektedir. Bu güç yasası (power-law) benzeri dağılım, ağın **ölçeksiz (scale-free)** özellikler taşıdığını göstermektedir — Barabási-Albert modeli ile tutarlı bir bulgudur.

---

## 5. Merkezilik Analizi

### 5.1 In-Degree Merkeziliği — En Çok Fine-Tune Edilen Temel Modeller

| Sıra | Model | In-Degree | Görev Türü |
|------|-------|-----------|------------|
| 1 | google/gemma-4-31B-it | 0.00427 | image-text-to-text |
| 2 | google/gemma-4-26B-A4B-it | 0.00409 | image-text-to-text |
| 3 | Qwen/Qwen3.5-9B | 0.00409 | image-text-to-text |
| 4 | Qwen/Qwen3.5-27B | 0.00335 | image-text-to-text |
| 5 | Qwen/Qwen3-8B | 0.00335 | text-generation |
| 6 | Qwen/Qwen3-4B | 0.00316 | text-generation |
| 7 | Qwen/Qwen3-1.7B | 0.00316 | text-generation |
| 8 | meta-llama/Llama-3.2-1B-Instruct | 0.00316 | text-generation |
| 9 | Qwen/Qwen3-0.6B | 0.00297 | text-generation |
| 10 | meta-llama/Llama-3.1-8B-Instruct | 0.00297 | text-generation |

**Yorum:** Sıralamaya Google'ın Gemma-4 ailesinin öne çıktığı gözlemlenmektedir. Qwen modelleri toplu olarak değerlendirildiğinde listenin en dominant aktörü olduğu anlaşılmaktadır. Meta'nın LLaMA serisi de temel model konumunu korumaktadır. Tüm bu modellerin multimodal veya büyük dil modeli kategorisinde yer alması, günümüz topluluğunun ilgisinin text-generation ve image-text-to-text alanlarında yoğunlaştığını ortaya koymaktadır.

### 5.2 PageRank Merkeziliği — Küresel Etki

| Sıra | Model | PageRank | Görev Türü |
|------|-------|----------|------------|
| 1 | Qwen/Qwen3.5-27B | 0.003359 | image-text-to-text |
| 2 | Qwen/Qwen3.5-9B | 0.003247 | image-text-to-text |
| 3 | Qwen/Qwen3-0.6B-Base | 0.003219 | text-generation |
| 4 | Qwen/Qwen3.5-9B-Base | 0.003009 | image-text-to-text |
| 5 | google/gemma-4-26B-A4B-it | 0.002967 | image-text-to-text |
| 6 | google/gemma-4-31B-it | 0.002886 | image-text-to-text |
| 7 | Qwen/Qwen2.5-7B | 0.002849 | text-generation |
| 8 | Qwen/Qwen3-8B-Base | 0.002676 | text-generation |
| 9 | mistralai/Mistral-Small-3.1-24B-Base-2503 | 0.002634 | unknown |
| 10 | Qwen/Qwen3-4B-Base | 0.002561 | text-generation |

**Yorum:** PageRank, in-degree'den farklı olarak yalnızca ne kadar referans alındığını değil, *kimlerin* referans aldığını da hesaba katmaktadır. Qwen'in hem *Base* hem de *Instruct* versiyonlarının üst sıralarda yer alması, topluluğun Qwen ailesini köklü bir temel model olarak benimsediğini göstermektedir. Mistral'in 9. sıraya girmesi, nispeten daha az in-degree'ye karşın etkili modeller tarafından referans alındığını yansıtmaktadır.

### 5.3 Closeness Merkeziliği — Hızlı Yayıcılar

| Sıra | Model | Closeness | Yorum |
|------|-------|-----------|-------|
| 1 | Qwen/Qwen3.5-9B | En yüksek | En kısa sürede tüm ağa ulaşan |
| 2 | Qwen/Qwen3-8B | Yüksek | Merkezi konumlu temel model |
| 3 | Qwen/Qwen3-4B | Yüksek | Geniş komşuluk erişimi |
| 4 | google/gemma-3-12b-it | Yüksek | Farklı bileşenlere köprü |
| 5 | Qwen/Qwen3-1.7B | Yüksek | Hafif model, geniş benimseme |

**Yorum:** Closeness değerleri, bağlantısız düğümlerin çokluğu nedeniyle (3.558 bileşen) genel olarak düşük çıkmaktadır. En yüksek closeness'a sahip modeller aynı zamanda yüksek in-degree'ye sahiptir; bu durum popüler temel modellerin ağdaki bilgi yayılımında da merkezi rol oynadığını teyit etmektedir.

### 5.4 Eigenvector Merkeziliği — Etkili Düğümler

| Sıra | Model | Eigenvector | Yorum |
|------|-------|-------------|-------|
| 1 | Qwen/Qwen3.5-9B | En yüksek | Etkili modellerce referans alınan |
| 2 | Qwen/Qwen3-8B | Yüksek | Önemli komşulara sahip |
| 3 | Qwen/Qwen3-4B | Yüksek | Kaliteli ağ konumu |
| 4 | Qwen/Qwen3-1.7B | Yüksek | Geniş ailenin parçası |
| 5 | google/gemma-3-12b-it | Orta-yüksek | Google prestiji ile desteklenen |

**Yorum:** Eigenvector merkeziliği, yalnızca doğrudan bağlantıları değil, bağlantıların kalitesini de ölçmektedir. Sonuçlar PageRank ve In-Degree ile büyük ölçüde örtüşmekte; Qwen ailesinin sadece sayısal değil niteliksel açıdan da ağa hâkim olduğunu göstermektedir.

### 5.5 Betweenness Merkeziliği — Ekosistem Köprüleri

| Sıra | Model | Betweenness | Görev Türü |
|------|-------|-------------|------------|
| 1 | Qwen/Qwen3.5-9B | 9.67 × 10⁻⁷ | image-text-to-text |
| 2 | google/gemma-3-12b-it | 7.60 × 10⁻⁷ | image-text-to-text |
| 3 | Qwen/Qwen3-8B | 6.22 × 10⁻⁷ | text-generation |
| 4 | Qwen/Qwen3-4B | 5.87 × 10⁻⁷ | text-generation |
| 5 | Qwen/Qwen3-1.7B | 5.87 × 10⁻⁷ | text-generation |
| 6 | meta-llama/Llama-3.1-8B-Instruct | 5.53 × 10⁻⁷ | text-generation |
| 7 | Qwen/Qwen2.5-Coder-7B-Instruct | 5.53 × 10⁻⁷ | text-generation |
| 8 | Qwen/Qwen3.5-35B-A3B | 5.53 × 10⁻⁷ | image-text-to-text |
| 9 | Qwen/Qwen3-0.6B | 5.53 × 10⁻⁷ | text-generation |
| 10 | Qwen/Qwen3-14B | 5.18 × 10⁻⁷ | text-generation |

**Yorum:** Betweenness değerlerinin genel olarak düşük olması, ağın son derece seyrek ve parçalı yapısıyla örtüşmektedir; bilgi akışı köprüsü rolü birkaç model arasında paylaşılmaktadır. `Qwen/Qwen3.5-9B` ve `google/gemma-3-12b-it`, hem in-degree hem de betweenness açısından güçlü olmaları nedeniyle ağda çift işlevli (hem kaynak hem köprü) bir konumdadır.

---

## 6. Organizasyon Dominansı

### 6.1 İndirme Sayısına Göre İlk 10

| Organizasyon | Model Sayısı | Toplam İndirme | Ort. PageRank |
|-------------|-------------|----------------|---------------|
| sentence-transformers | 47 | 295.727.742 | 0.000153 |
| Qwen | 239 | 275.691.630 | 0.000524 |
| google | 127 | 99.958.585 | 0.000343 |
| openai | 19 | 88.188.257 | 0.000381 |
| google-bert | 11 | 77.225.575 | 0.000167 |
| BAAI | 21 | 69.095.165 | 0.000245 |
| FacebookAI | 7 | 62.725.254 | 0.000300 |
| facebook | 131 | 61.411.448 | 0.000156 |
| pyannote | 10 | 41.312.191 | 0.000136 |
| timm | 157 | 40.994.198 | 0.000136 |

**Yorum:**  
- **sentence-transformers**, yalnızca 47 modelle en yüksek toplam indirme rakamına ulaşmıştır. Bu sonuç, `all-MiniLM-L6-v2` modelinin olağanüstü popülerliğinden kaynaklanmaktadır (tek başına ~201 milyon indirme).  
- **Qwen**, hem model sayısı (239) hem de toplam indirme açısından üst sıralarda olup en yüksek ortalama PageRank'e sahiptir; bu durum Qwen'i ağın en sistematik ve etkili aktörü yapmaktadır.  
- **Google**, geniş model portföyü ve yüksek PageRank ortalamasıyla akademik ve endüstriyel etkisini korumaktadır.  
- **OpenAI**, yalnızca 19 modelle 88 milyon indirmeye ulaşmıştır; bu sonuç, az ama yüksek etkili model stratejisini yansıtmaktadır.

---

## 7. Topluluk Tespiti (Louvain)

| Parametre | Değer |
|-----------|-------|
| Topluluk Sayısı | 3.558 |
| Modülarite | **0.9947** |

**Yorum:** Modülarite değeri olağanüstü yüksektir (0.9947 / maksimum 1.0). Bu durum, ağın neredeyse tamamen izole bileşenlerden oluştuğunu ve toplulukların zayıf bileşen yapısıyla birebir örtüştüğünü göstermektedir. Pratik anlamı şudur: fine-tuning zincirleri genellikle kısa ve kapalıdır; yani modeller, platformlar arası geniş bir ağda değil, kendi "mini ekosistemi" içinde fine-tune edilmektedir.

Bu bulgu sosyal ağ teorisi açısından da önemlidir: platformun henüz tam anlamıyla **birleşik bir ağ** olmadığını, bunun yerine birbirinden büyük ölçüde bağımsız binlerce paralel geliştirme akışının var olduğunu ortaya koymaktadır.

### Görev Türüne Göre Alt Ağ Karşılaştırması

| Görev Türü | Model Sayısı | Kenar Sayısı | Yoğunluk | En Merkezi Model |
|------------|-------------|--------------|----------|-----------------|
| text-generation | 1.191 | 503 | 0.000355 | Qwen3-0.6B-Base |
| unknown | 1.278 | 171 | 0.000105 | Mistral-Small-3.1-24B-Base |
| image-text-to-text | 497 | 235 | 0.000953 | Qwen3.5-27B |
| token-classification | 454 | 1 | 0.000005 | bert-base-NER |
| feature-extraction | 197 | 10 | 0.000259 | bge-base-en-v1.5 |
| sentence-similarity | 193 | 17 | 0.000459 | bge-m3 |

**Yorum:** `image-text-to-text` alt ağı, nispeten küçük model sayısına rağmen en yüksek yoğunluğa (0.000953) sahiptir; bu sonuç, multimodal modellerin birbirini daha sık referans aldığını ve bu alanda daha tutarlı bir ekosistemi işaret etmektedir. `token-classification` alt ağının neredeyse hiç kenarı bulunmaması, bu alandaki modellerin büyük ölçüde bağımsız biçimde geliştirildiğini göstermektedir.

---

## 8. Kırılganlık Analizi

### 8.1 Hedefli Düğüm Silme (PageRank Sırası)

| Adım | Kaldırılan Model | Kalan Kenar | Azalma | Bileşen Sayısı |
|------|-----------------|-------------|--------|----------------|
| Başlangıç | — | 1.831 | — | 3.558 |
| 1 | Qwen3.5-27B | 1.813 | %1,0 | 3.575 |
| 2 | Qwen3.5-9B | 1.790 | %2,2 | 3.597 |
| 3 | Qwen3-0.6B-Base | 1.782 | %2,7 | 3.604 |
| 4 | Qwen3.5-9B-Base | 1.781 | %2,7 | 3.604 |
| 5 | gemma-4-26B-A4B-it | 1.759 | %3,9 | 3.625 |

**Yorum:** İlk 5 kritik model kaldırıldığında kenar sayısı yaklaşık %3,9 azalmakta ve bileşen sayısı 3.558'den 3.625'e yükselmektedir. Bu sonuçlar birkaç önemli çıkarım sağlamaktadır:

1. **Tek nokta kırılganlığı düşük görünmektedir.** Bireysel modellerin çıkarılması kenar kaybını görece sınırlı tutmaktadır; ancak zincir etkisiyle bileşen sayısının hızla artması, parçalanmanın kümülatif olduğunu göstermektedir.  
2. **Qwen ailesinin stratejik riski:** Üst 5 sıranın 4'ünü Qwen modellerinin oluşturması, Qwen'e yönelik platform politikası değişikliklerinin veya telif hakları kısıtlamalarının geniş yankı uyandırabileceğini ortaya koymaktadır.  
3. **Gerçek ekosistem kırılganlığı:** Kenar kaybından ziyade bileşen artışı daha kritik bir göstergedir; zira her yeni bileşen, kopan bir fine-tuning zincirini temsil etmektedir.

### 8.2 Rastgele vs. Hedefli Düğüm Çıkarma Karşılaştırması

Ağın dayanıklılığını kapsamlı biçimde değerlendirmek için üç hedefli strateji (PageRank, In-Degree, Betweenness bazlı) ile rastgele çıkarma stratejisi 30 adım boyunca karşılaştırılmıştır.

| Strateji | 10. adımda kalan kenar | Parçalanma hızı |
|----------|----------------------|-----------------|
| Hedefli — PageRank | ~%6 azalma | Hızlı |
| Hedefli — In-Degree | ~%7 azalma | Hızlı |
| Hedefli — Betweenness | ~%5 azalma + max bileşen artışı | En yüksek parçalanma |
| Rastgele | ~%0,5 azalma | Yavaş ve dirençli |

**Yorum:** Bulgular, ölçeksiz ağ teorisiyle tam uyum içindedir:

1. **Rastgele arızalara yüksek direnç:** Rastgele çıkarmada kenar kaybı neredeyse ihmal edilebilir düzeyde kalır; bu durum, ağın hatalara karşı doğal dayanıklılığını yansıtmaktadır.

2. **Hedefli saldırılara yüksek kırılganlık:** Kritik hub modellerin (özellikle Qwen ve Gemma ailelerinin) kaldırılması, kenar sayısını ve bağlantılılığı hızla düşürmektedir.

3. **Betweenness stratejisi en yıkıcıdır:** Köprü düğümleri hedef alan saldırı, ağı en hızlı parçalayan strateji olup gerçek dünyadaki platform politikası risklerine (telif, erişim kısıtlaması) en iyi karşılık gelen senaryodur.

---

## 9. Ağ Görselleştirmesi

Çalışmada oluşturulan dört görsel, farklı analitik katmanları özetlemektedir:

| Dosya | İçerik |
|-------|--------|
| `merkezilik_analizi.png` | 5 merkezilik ölçütü (Degree, Betweenness, Closeness, Eigenvector, PageRank) için ilk 15 modelin çubuk grafikleri |
| `organizasyon_analizi.png` | İndirme sayısı ve model sayısına göre organizasyon sıralamaları |
| `model_agi_gorseli.png` | Top 50 modelin spring_layout ağ grafiği (düğüm boyutu = PageRank, renk = Louvain topluluğu) |
| `kirilganlik_analizi.png` | Hedefli saldırı (PageRank bazlı) altında kenar kaybı ve bileşen artışı |
| `dayaniklilik_karsilastirma.png` | Rastgele vs. 3 hedefli strateji karşılaştırması (30 adım) |
| `derece_dagilimi.png` | In-Degree, Out-Degree log-log dağılımı ve genel derece histogramı |
| `hf_model_agi.gexf` | Gephi'de ileri görselleştirme için GEXF formatında dışa aktarım |

---

## 10. Tartışma

### 10.1 Yapay Zeka Dersiyle Kesişim

Bu çalışma, AI dersinde ele alınan temel kavramları sosyal ağ analizi çerçevesinde somutlaştırmaktadır:

**Transfer Learning:** Ağdaki yönlü kenar yapısı, bilginin temel modellerden uzmanlara nasıl aktarıldığını matematiksel olarak temsil etmektedir. Yüksek in-degree'e sahip modeller birer "bilgi kaynağı" işlevi görmekte; bu durum, transfer learning'in teorik altyapısıyla doğrudan örtüşmektedir.

**Model Mimarileri:** Listenin üst sıralarında LLaMA, Qwen ve Gemma mimarilerinin yer alması, bu mimarilerin standardizasyonu teşvik eden açık ağırlıklı modeller haline geldiğini teyit etmektedir. Bu bulgu, ders kapsamında incelenen "foundational model" kavramına somut bir örnek sunmaktadır.

**Açık Kaynak Dinamikleri:** Organizasyon analizi, açık kaynak AI'ın birkaç büyük aktörün etrafında şekillendiğini ortaya koymaktadır. Özellikle Qwen'in hem nicelik hem nitelik açısından ağa hakimiyeti, Çin kökenli bir organizasyonun küresel açık kaynak AI ekosistemindeki yükselen konumunu gözler önüne sermektedir.

### 10.2 Sosyal Ağ Teorisiyle Bağlantı

| SNA Kavramı | Uygulamada Karşılığı |
|-------------|---------------------|
| **Prestij (Prestige)** | PageRank skoru yüksek modeller — topluluğun güvendiği temel modeller |
| **Köprü (Bridge)** | Betweenness yüksek modeller — ekosistemi farklı görev kümeleri arasında bağlayan modeller |
| **Homofiliye** | Aynı görevi yapan modellerin birbirini fine-tune etmesi |
| **Ağ Parçalanması** | Yüksek modülarite (0.9947) — ekosistemin henüz tek bir birleşik ağ olmadığı |
| **Ölçeksizlik** | Az sayıda modelin ağın büyük bölümünü kontrol etmesi (güç yasası dağılımı) |

---

## 11. Sonuç

Bu çalışma, Hugging Face Model Ekosistemi'nin sosyal ağ analizi aracılığıyla incelenmesinin hem teknik hem de kavramsal düzeyde değerli bulgular sunduğunu göstermiştir. Başlıca sonuçlar şöyle özetlenebilir:

1. **Ekosistem Qwen ve Google etrafında şekillenmektedir.** Her iki organizasyon da merkezilik, indirme ve etki metrikleri açısından listelere hâkimdir.

2. **Ağ yapısal olarak parçalıdır.** Modülarite 0.9947 ile neredeyse teorik maksimuma ulaşmakta; fine-tuning zincirleri genellikle kendi içine kapalı kısa döngüler oluşturmaktadır.

3. **image-text-to-text alt ağı en yoğundur.** Multimodal modeller, diğer görev türlerine kıyasla daha sıkı bir referans ağı oluşturmaktadır.

4. **Kırılganlık kümülatiftir.** Tek bir modelin kaldırılması sınırlı etki yaratırken, üst 5 modelin çıkarılması bileşen sayısını ~%1,9 artırmaktadır.

5. **sentence-transformers/all-MiniLM-L6-v2** en çok indirilen model olmaya devam etmekte, bu durum anlam tabanlı arama ve gömme (embedding) uygulamalarının ne denli yaygınlaştığını göstermektedir.

### Çalışmanın Güçlü Yönleri

- Geniş ölçekli gerçek veri (5.000 model, 1.831 ilişki) kullanılmıştır.
- Beş farklı merkezilik ölçütü uygulanmış ve karşılaştırmalı yorumlanmıştır.
- Rastgele ve hedefli dayanıklılık senaryoları sistematik biçimde karşılaştırılmıştır.
- Sonuçlar hem sosyal ağ teorisi hem de yapay zeka ekosistemi bağlamında yorumlanmıştır.

### Çalışmanın Sınırlılıkları

1. **Veri kapsamı:** API'dan çekilen 5.000 model, Hugging Face Hub'daki toplam 1.000.000+ modelin yalnızca küçük bir kesitini temsil etmektedir. Alınan örneklemin "en güncel" modellere odaklanması, eski modelleri ve nadir kullanım alanlarını kapsam dışında bırakmaktadır.

2. **Meta-veri eksikliği:** Modellerin %23,8'inin `pipeline_tag` bilgisi `unknown` olarak işaretlenmiştir. Bu durum görev türü analizlerinin kapsamını kısıtlamaktadır.

3. **Kenar tanımının sınırlılığı:** Yalnızca `base_model` alanı dolu olan modeller arasında kenar oluşturulmuştur. Bilgi transferinin dolaylı yollarla (örneğin aynı mimari ailesi içindeki örtük esinlenme) gerçekleştiği durumlar kapsam dışında kalmaktadır.

4. **Dinamik yapı göz ardı edilmektedir:** Analiz tek bir zaman noktasının anlık görüntüsüdür; oysa Hugging Face ekosistemi günlük olarak değişmektedir. Zaman serisi analizi yapılmamıştır.

5. **Topluluk algoritması:** Yalnızca Louvain algoritması uygulanmıştır. Girvan-Newman veya Label Propagation gibi alternatiflerle karşılaştırma yapılmamıştır.

---

## Kaynakça

1. Wolf, T., et al. (2020). *Transformers: State-of-the-Art Natural Language Processing.* EMNLP 2020.  
2. Blondel, V. D., et al. (2008). *Fast unfolding of communities in large networks.* Journal of Statistical Mechanics.  
3. Brin, S., & Page, L. (1998). *The anatomy of a large-scale hypertextual web search engine.* Computer Networks.  
4. Barabási, A.L. (2016). *Network Science.* Cambridge University Press.  
5. Hugging Face Hub: https://huggingface.co/models  

---

*Bu rapor, Sosyal Ağ Analizi dersi kapsamında gerçekleştirilen proje çalışmasının yazılı çıktısıdır. Analizlerin tamamı Python/NetworkX kullanılarak gerçekleştirilmiş; görseller ve GEXF dosyası proje dizininde mevcuttur.*
