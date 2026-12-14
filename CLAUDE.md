# CLAUDE.md — Bulanık Mantık Dönem Projesi (NF-MTAR Yeniden Gerçekleştirme)

Bu dosya, projenin bağlamını ve alınmış bütün tasarım kararlarını içerir (Parça 1–10).
Kod yazarken bu kararlara uy; bir karardan sapman gerekirse önce sor.
"BEKLEMEDE" işaretli bölümler henüz netleşmedi; o kısımları uydurma, sor.

Son güncelleme: 14 Aralık 2026 akşam (resmi ağ sonuçları, §5.25)

---

## 1. Proje bağlamı

- **Ders:** Bulanık Mantık dönem projesi (İstanbul Üniversitesi-Cerrahpaşa, Bilgisayar Mühendisliği)
- **Referans makale:** M. Shabana Parveen ve P. T. V. Bhuvaneswari, "A neuro-fuzzy multi-topology adaptive routing framework for QoS-aware healthcare IoT communications," *Scientific Reports*, vol. 16, art. 3330, 2026. doi: 10.1038/s41598-025-33235-9
- **Teslim:** belgeler 16 Kasım'da teslim edildi; sunum ve sözlü savunma sonra (tarih belli değil). §5.21.
- **Puanlama:** Sunum 20, Yeniden gerçekleştirme 30, Özgün katkı 30, Rapor + GitHub 20.
- **Önemli kurallar (yönergeden):**
  - Git commit geçmişi geliştirme sürecini göstermeli; küçük ve anlamlı commit'ler at.
  - Öğrenci teslim edilen her satırı savunmada açıklayabilmeli. Kodu okunabilir yaz; her modülün başında
    hangi denklemi/kararı uyguladığını belirten docstring olsun.
  - Dış kaynaktan alınan kod varsa kaynağı yorumda ve README'de belirt.
  - Gizli bilgi (token, parola) repoya girmemeli.
  - Raporda "Generative AI Usage Disclosure" bölümü olacak; Claude Code kod geliştirmede kullanılıyor.

## 2. Makalenin özü (kısa)

NF-MTAR iki bileşenden oluşur:

1. **V-SDN:** Merkezi bir controller, fiziksel sensör ağını üç sanal topolojiye böler:
   Eliptik (E, kritik trafik), Doğrusal (L, düzenli trafik), Rastgele (R, kritik olmayan trafik).
   Her topolojiye Tablo 1'deki QoS politikası uygulanır.
2. **Neuro-fuzzy arama motoru:** Her topolojide düğümleri 5 girdiyle puanlar, rank hesaplar, en iyi düğümü
   **root** seçer, en düşük maliyetli yolu bulur. Parametreler geri yayılımla güncellenir.

Makalede COOJA + MATLAB + OpenDaylight kullanılmış; kod/veri paylaşılmamış. Kendi Python simülatörümüzü
yazıyoruz. Sayısal sonuçların makaleyle birebir tutması beklenmiyor; trendler ve göreli farklar karşılaştırılacak.
Makalede çok sayıda tanımsız parametre ve işaret/birim hatası var; aşağıdaki kararlar bunları düzeltir.

## 3. Teknoloji yığını

- Python 3.11+
- `numpy`, `networkx`, `matplotlib`, `pandas`, `scipy`, `pyyaml`, `torch` (eğitim için)
- Simülasyon: ayrık olay simülasyonu (`heapq` ile kendi olay kuyruğu veya `simpy`)
- Her koşu bir `seed` ile tekrarlanabilir (numpy Generator, networkx seed, torch seed).
- requirements.txt'te sürümler sabitlensin.

## 4. Repo yapısı (yönerge §9'a göre)

```
fuzzy-logic-project/
├── README.md
├── LICENSE
├── CLAUDE.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── default.yaml              # tüm simülasyon parametreleri
│   └── paper_reference.yaml      # makalenin raporladığı değerler (karşılaştırma için)
├── src/nfmtar/
│   ├── __init__.py
│   ├── config.py                 # YAML -> dataclass
│   ├── network/
│   │   ├── graph.py              # fiziksel ağ (unit disk graph), düğüm durumu
│   │   ├── radio.py              # 802.15.4 iletim, gecikme, kayıp, enerji
│   │   └── partition.py          # V_E, V_L, V_R + bağlantısallık kontrolü
│   ├── traffic.py
│   ├── controller.py             # V-SDN: politika, tetikleyiciler, histerezis, kararları uygulama
│   ├── router.py                 # kenar maliyeti, ters yönlü Dijkstra, iki aşamalı yol
│   ├── engine/
│   │   ├── base.py               # ScoringStrategy arayüzü
│   │   ├── baselines.py          # B1, B2, B3
│   │   ├── fuzzy.py              # bulanık çıkarım motoru (§5.14)
│   │   ├── oracle.py             # kâhin etiketleri (§5.16)
│   │   ├── trainer.py            # eğitim (§5.16)
│   │   └── rank.py               # rank ve root seçimi (§5.17)
│   ├── metrics.py
│   └── simulation.py             # kapalı döngü ana simülasyon
├── experiments/
│   ├── build_training_data.py
│   ├── train.py
│   ├── baseline/                 # baseline koşu scriptleri
│   ├── proposed/                 # önerilen yöntem koşu scriptleri
│   └── analysis/                 # istatistik, grafik, makale karşılaştırması
├── data/                         # üretilmiş eğitim verisi (büyükse .gitignore + üretim talimatı README'de)
├── results/
│   ├── figures/
│   ├── tables/
│   └── models/                   # eğitilmiş bulanık parametreler (json)
├── tests/
├── presentation/presentation.pdf
├── report/report.pdf
└── references/README.md
```

## 5. Tasarım kararları

### 5.1 Fiziksel ağ
- Alan: varsayılan 300 m × 300 m (makale vermiyor; config'den).
- Düğüm sayısı: 100–200 (varsayılan 150). Radyo menzili: 50 m (makaleden).
- Fiziksel topoloji: unit disk graph — mesafesi ≤ 50 m olan düğümler arasında kenar
  (COOJA'nın varsayılan UDGM radyo ortamıyla benzer).
- Yeniden üretim ölçütü (strict modda): her topolojinin indüklenmiş alt çizgesi kendi edge router'ına bağlı
  olmalı; değilse `default_rng([seed, deneme])` ile yeniden üret. Fiziksel ağın tamamının bağlı olması strict
  modda aranmaz (yollar zaten topoloji içinde). shared modda (§5.9) ayrıca fiziksel ağın bağlılığı aranır.
  Deneme sayısı loglanır ve runs.csv'ye yazılır (seçim yanlılığı raporlanabilsin).
  E0 analizinde (`enforce_partition_connectivity: false`) yeniden üretim yapılmaz, yalnızca ölçülür.

### 5.2 Yerleşim ve topoloji isimlerinin anlamı
Makale "eliptik/doğrusal/rastgele" topolojileri biçimsel olarak tanımlamıyor. Yorumumuz (hastane senaryosu):
- **Eliptik (kritik):** düğümler alan içindeki bir elips bölgede (yoğun bakım) sıkı küme halinde.
- **Doğrusal (düzenli):** düğümler bir koridor boyunca (dar dikdörtgen şerit).
- **Rastgele (kritik olmayan):** düğümler Edge-R'ye bitişik dikdörtgen bir bölgede düzgün rastgele
  (`r_placement: region`, varsayılan). Bölge alanı A_R = n_R · π · R² / r_target_degree
  (varsayılan r_target_degree = 10; 45 düğüm için ≈ 35.000 m², ör. ~190 × 185 m). Bölge boyutları E2'de
  yoğunluk sabit ölçeklemeyle birlikte ölçeklenir.
  `r_placement: uniform` (bütün alana düzgün) YALNIZCA E0 analizi için korunur. E0 bulgusu (30 seed, yeniden
  üretimsiz): uniform yerleşimde R sensörlerinin ortalama 32,1/45'i (%71; en az 8, en çok 45) kendi alt çizgesinde
  kopuk; kopukların yalnızca %42'sinin fiziksel yolu var; fiziksel ağ seed'lerin yalnızca %7'sinde bağlı; zorunlu
  yeniden üretimde 100 denemede başarı %23. Region yerleşimde kopuk R ortalama 0,53/45 (%1,2), zorunlu yeniden
  üretim ortalama 0,23 deneme (en çok 2), başarı %100. İlk koşudaki 19,5/45 değeri fiziksel bağlılığa koşullanmış
  bir örneklemdi (seçim yanlılığı örneği; raporda kullanılacak). Makalenin tartışmadığı risk.
  Region modunda R alt çizgesinin etkin ortalama derecesi ~7,7 (r_target_degree = 10, sınır etkisi hariç nominal).
  R bölgesi E elipsiyle fiziksel olarak örtüşebilir: strict modda yolları etkilemez, paylaşılan kanalda sınıflar
  arası çekişmeyi etkiler (bilinçli, gerçekçi; §5.5).
Sınıf oranları config'den (varsayılan E/L/R = 0.3/0.4/0.3).

### 5.3 Bölümleme
- Atama **deterministik**: her sensör ürettiği trafik sınıfına göre bir topolojiye girer
  (makaledeki Denk. 2'nin olasılıkları tanımsız; one-hot kabul ediyoruz).
- **Basitleştirici varsayım:** her düğüm yalnızca tek trafik sınıfı üretir.
- Bölümler **ayrık** (makaledeki gibi). Her topolojinin indüklenmiş alt çizgesinin kendi edge router'ına
  bağlı olduğu kontrol edilir; değilse uyarı + log (kopuk düğüm sayısı metrik olarak kaydedilir).
- Kod, örtüşen bölümlemeye genişletilebilir olsun (node -> set(topology)).

### 5.4 Root ve edge router
- Her topolojinin **sabit** bir edge router'ı var (Edge-E, Edge-L, Edge-R), alan kenarına yakın.
- **Root** = edge router'dan ayrı, topoloji içinden seçilen koordinatör (küme başı benzeri).
  Veri yolu iki aşamalı: sensör -> root -> edge router. Root veri birleştirme YAPMAZ (makalede yok).
- **Bypass:** root'a topoloji içinden ulaşamayan ama edge router'a yolu olan sensör root'u atlayıp doğrudan edge
  router'a gider (`RoutePlan.bypass`). Bütün yöntemlerde aynı kural; bypass edilen paket oranı metrik olarak loglanır.

### 5.5 Radyo, gecikme, enerji
- IEEE 802.15.4: 250 kbit/s, çerçeve ≤ 127 B, çerçeve başına veri ~90 B (config). Büyük paketler
  parçalanır; bir parça kaybolursa paket kaybolur.
- Atlama başına gecikme = kuyruk bekleme + parça_sayısı × (çerçeve_bit / 250000)
  + CSMA/CA geri çekilme (rastgele, 0–7 × 320 µs, parça başına) + işlem süresi (config).
- Gecikme bileşenleri (kuyruk, iletim, geri çekilme, işlem) paket logunda ayrı tutulsun.
- **Paylaşılan kanal, yerel çekişme:** kanal ağ genelinde tek bir 250 kbit/s havuz DEĞİLDİR (mekânsal yeniden
  kullanım olmazsa ağ anında doyar). Bir düğüm, taşıyıcı algılama menzilindeki (`cs_range`, varsayılan 50 m) başka
  bir düğüm iletim yaparken iletime başlayamaz; CSMA/CA geri çekilmesiyle yeniden dener. Gizli terminal
  çarpışmaları modellenmez; kayıplar PRR ile temsil edilir (COOJA UDGM'ye benzer basitleştirme).
- **Sınıf önceliği MAC'te (π1, π2):** strict modda bir düğüm yalnızca kendi sınıfını taşıdığından sınıflar ancak
  paylaşılan ortamda karşılaşır. Öncelik 802.11e EDCA benzeri iki mekanizmayla uygulanır:
  (a) sınıf bazlı geri çekilme: macMinBE kritik 2, düzenli 3, kritik olmayan 5; macMaxBE 5;
  (b) sınıf bazlı AIFS: kanal boş algılandıktan sonra geri çekilme sayımına başlamadan önce sabit ek bekleme
  (`aifs_slots`, birim geri çekilme periyodu cinsinden; kritik 0, diğerleri kalibrasyonla belirlenir).
  Yalnızca (a) ile doygun yükte ulaşılan pay 0,382 / 0,392 / 0,226 (kalibrasyon CSV'si; hedef 0,80 / 0,15 / 0,05);
  bu yüzden (b) eklendi.
  Geri çekilme aralığını daraltmak tercih edilmedi: çarpışmalar modellenmediği için küçük BE'nin doğal bedeli yok,
  ayarı keyfi olur; AIFS ise güçlü sınıf ayrımı için standarttaki yerleşik mekanizma.
  **Kalibrasyon** (`experiments/calibration/mac_aifs.py`): doygun üç gönderici (sınıf başına bir, hepsi cs menzilinde,
  20 s, 5 seed); düzenli AIFS ∈ {0, 1, 2, 3, 4, 5, 6}, kritik olmayan AIFS ∈ {2, 4, 5, 6, 7, 8, 10}; hedefe L1
  uzaklığı en küçük çift seçilir ve config'e yazılır; tablo `results/tables/mac_aifs_calibration.csv`. Seçilen değer
  için doğruluk kaynağı config'tir. 80/15/5'in tam tutması beklenmez; en yakın değer ve kalan sapma raporlanır.
  (İlk ızgarada en iyi çift 4/7, L1 = 0,175; ızgara dışı 5/7 denemesi L1 = 0,058 verdiği için ızgara inceltildi.)
  **Seçilen:** düzenli 5, kritik olmayan 7 (paylar 0,814 / 0,165 / 0,021; L1 = 0,058). Seçim önceden tanımlı L1
  ölçütüyle yapıldı. 5/8 (L1 = 0,069; doygunlukta kritik olmayan düşmesi 0,14'e karşı 0,23) neredeyse eşdeğer;
  duyarlılık olarak raporlanacak. Üç hedefi aynı anda tutan nokta yok; düzenli payı AIFS 5→6'da 0,16'dan 0,08'e
  düşüyor (ayar ayrık ve hassas). L1 ısı haritası raporda şekil olarak kullanılacak.
  **Doygun gönderici zamanlama kuralı:** bir sonraki paket, önceki iletimin (başarılı ya da kayıp) MAC bitişinden
  işlem süresi (`radio.processing_delay_s`, 1 ms) sonra hazır olur; tek kaynak `RadioModel.next_packet_ready_s`. Kalibrasyon bu kurala bağlıdır: boşluksuz modelde katı öncelik, yüksek AIFS'li sınıfları tamamen aç
  bırakıyor (EDCA'nın bilinen açlık davranışı). `simulation.py`'deki düğüm servis döngüsü AYNI işlem süresi kuralını
  kullanmalıdır; aksi halde kalibrasyon simülasyona taşınmaz.
  **AIFS'nin bedeli:** AIFS boş kanalda da her çerçeveye eklenir (düzenli +1,28 ms, kritik olmayan +2,24 ms;
  1024 B'lik 12 parçalı paket atlama başına ~+27 ms). `HopResult.aifs_s` ayrıca loglanır; raporda önceliğin gecikme
  bedeli olarak gösterilir. Doygunlukta kritik olmayan paketlerin bir kısmı (π10 = 1 nedeniyle) kanal erişim
  hatasıyla düşer; E1'in yüksek yük ayağında yorumlanırken dikkate alınacak.
  **Yorum:** π1 doygun yükte bir airtime öncelik hedefidir; doygun olmayan yükte her sınıf sunduğu yük kadar pay
  alır. Değerlendirmenin asıl ölçütü sınıf bazlı gecikme, PDR ve QoS memnuniyetidir; airtime payı ek metriktir.
  B1-plain: bütün sınıflar BE 3, AIFS 0, tek FIFO kuyruk. Gözlem: öncelik yokken airtime'ın en büyük payını büyük
  paketli kritik olmayan sınıf alıyor (0,234 / 0,340 / 0,426; kalibrasyon CSV'si) — politikanın gerekçesi olarak
  raporda kullanılacak.
- Modellenmeyenler (sınırlılık): ACK çerçeveleri, CCA süresi, boşta dinleme enerjisi. Mutlak ömür değerleri
  bu yüzden iyimserdir; yöntemler arası karşılaştırma aynı varsayımla yapıldığı için adil kalır.
- shared modda aktarıcı düğümde sınıf başına kuyruk, π2'ye göre katı öncelikli servis.
- Link kalitesi: mesafeye bağlı PRR, menzile yaklaştıkça düşen lojistik fonksiyon (parametreler config).
- Enerji: birinci dereceden radyo modeli (E_elec = 50 nJ/bit, ε_amp = 100 pJ/bit/m²);
  başlangıç enerjisi config (varsayılan 2 J). Enerjisi biten düğüm ölür.

### 5.6 Trafik — `traffic.py`

| Sınıf | Paket boyutu | Varış süreci (load_multiplier = 1) | Gerekçe |
|---|---|---|---|
| Kritik (E) | 64 B | Poisson, 1 paket/s + kritik bakım epizotları | Olay güdümlü alarmlar; makale: kritik bakımda 10 paket/s'ye kadar |
| Düzenli (L) | düzgün 128–256 B | Periyodik 1 paket/s, rastgele faz, ±%10 düzgün titreşim | Periyodik yaşamsal bulgu örneklemesi; makale: rutin kayıtlar 1 paket/s |
| Kritik olmayan (R) | düzgün 512–1024 B | Poisson, 0,2 paket/s | Arka plan senkronizasyonu, yedekleme |

- **Kritik bakım epizotları:** her kritik düğüm için epizot başlangıçları Poisson (ortalama 5 dakikada bir), süre
  30 s; epizot boyunca hız 10 paket/s (makaledeki üst sınır). Amaç: (1) makalenin kritik bakım senaryosunu temsil
  etmek, (2) trafik değişimi tetikleyicisini (§5.18, tetikleyici 2) gerçekten sınamak — durağan trafikte o tetikleyici
  hiç çalışmaz. Config: `critical_episodes: {enabled: true, mean_interval_s: 300, duration_s: 30, rate_pps: 10}`.
- `load_multiplier` yalnızca temel hızları ölçekler (epizot hızını değil). Varsayılanlar M6'daki kısa koşularla
  kalibre edilecek: hedef, orta yükte (1,0) baseline'ların ne çöktüğü ne de hep %100 PDR verdiği bir çalışma noktası.
- **Ortak rastgele sayılar (common random numbers):** trafik, yöntemden BAĞIMSIZ olarak seed'den önceden bir varış
  izi (trace) olarak üretilir ve bütün yöntemlere aynen verilir; her düğüm kendi RNG akışını kullanır
  (`numpy.random.SeedSequence(seed).spawn`). Böylece aynı seed'de bütün yöntemler birebir aynı paketleri görür;
  eşleştirilmiş istatistiğin (§5.19) gücünü artırır ve bir sınıfın parametresini değiştirmek diğerlerinin izini kaydırmaz.
- Paket kaydı: id, kaynak, sınıf, boyut, oluşturulma zamanı, son tarih (oluşturulma + π3; QoS memnuniyeti için).

### 5.7 Tablo 1 politika parametreleri

| Parametre | E | L | R | Kullanım |
|---|---|---|---|---|
| π1 Bant genişliği payı (%) | 80 | 15 | 5 | Hedef; MAC'te sınıf bazlı geri çekilmeyle yaklaşık uygulanır, ulaşılan airtime payı ölçülür (§5.5) |
| π2 Öncelik (1–7) | 7 | 4 | 1 | MAC geri çekilme sırası; shared modda aktarıcı kuyruk önceliği (§5.5) |
| π3 Maks. gecikme (ms) | 25 | 100 | 500 | Metrik eşiği |
| π4 Min. throughput (%) | 95 | 85 | 70 | Metrik eşiği |
| π5 Kayıp toleransı (%) | 0.1 | 1 | 5 | Metrik eşiği |
| π6 Enerji verimliliği ağırlığı | 0.3 | 0.5 | 0.8 | Yol maliyetinde λ3 (§5.9) |
| π7 Güvenlik seviyesi | — | — | — | Kapsam dışı |
| π8 Yedeklilik | — | — | — | Kapsam dışı |
| π9 Tampon (paket) | 16 | 8 | 4 | Kuyruk kapasitesi (makaledeki 512/256/128 KB sensör RAM'iyle uyumsuz; 4:2:1 oranı korundu) |
| π10 Yeniden iletim limiti | 5 | 3 | 1 | macMaxFrameRetries: çerçeve kaybından sonra yeniden iletim sayısı (deneme = 1 + π10). Kanal erişimi bundan bağımsız: macMaxCSMABackoffs = 4 (802.15.4 varsayılanı), bütün sınıflar |
| π11 Rota güncelleme (s) | 1 | 5 | 30 | Periyodik yeniden değerlendirme (§5.18) |
| π12 QoS izleme (ms) | 100 | 1000 | 10000 | Metrik örnekleme aralığı |

**Makaledeki Denk. 4 (QoS ağırlıklı toplamı) KODLANMAZ** (normalizasyonsuz toplam ters sonuç verir).
Yerine ölçülen **QoS memnuniyet oranı**: her sınıf için π3/π4/π5 eşiklerini sağlayan paket/pencere oranı.

### 5.8 Controller (V-SDN)
- Merkezi, global ağ görünümüne sahip.
- **Karar ile uygulama ayrı:** engine root/yol kararını hesaplar, controller uygular.
- Kontrol mesajı maliyeti varsayılan sıfır (raporda sınırlılık); `control_overhead` seçeneği için yer bırak.

### 5.9 Yol seçimi — `router.py`
Kenar maliyeti (u -> v), tüm terimler [0,1]'e normalize:
  cost(u,v) = λ1 · E_hop(d)/E_hop(R)  +  λ2 · (−log PRR(u,v)) / L_max  +  λ3 · depletion(u)
- E_hop(d) = 2·E_elec + ε_amp·d²: §5.5'teki birinci dereceden radyo modelinde bir atlamanın bit başına enerjisi
  (gönderim + alım). Varsayılan sabitlerle E_hop(0)/E_hop(R) ≈ 0,29, yani her atlamanın sabit bir enerji bedeli var.
  İlk sürümdeki d²/R² vekili bu sabiti içermediği için çok sayıda kısa atlamayı ödüllendiriyordu (seed 1'de NF-MTAR
  ort. 7,6–10 atlama, B1 2,6–2,9). Oysa aynı enerji modelinde tek 40 m atlama (≈260 nJ/bit) iki 20 m atlamadan
  (≈280 nJ/bit) ucuzdur. Düzeltme kendi enerji modelimizden türetildi; ad hoc atlama cezası değil.
  (Makalenin Denk. 20'sindeki doğrusal mesafe terimi de atlama başına sabit içermez; raporda not edilecek.)
- −log PRR: toplamı = −log(Π PRR) -> minimizasyon = en yüksek uçtan uca teslim olasılığı
  (L_max = −log(PRR_min), PRR_min config, ör. 0.05)
- depletion(u) = 1 − kalan/başlangıç enerji
- λ3 = π6 (E: 0.3, L: 0.5, R: 0.8); λ1 = λ2 = (1 − λ3)/2 (toplam 1; config'ten değiştirilebilir)
- Ölçülen davranış (seed 1, tek karar turu, sabit root; `experiments/diagnostics/route_stats.py`,
  `results/tables/route_stats_seed1*.csv`). Mesafe başına enerji E_hop(d)/d, d* = √(2·E_elec/ε_amp) ≈ 31,6 m'de
  en küçüktür; §5.9 yollarının ortalama atlama uzunluğu 28–31 m, B1'inki 34–37 m (en az atlama yollarında eşitlik
  keyfi kırıldığı ve son atlamalar kısa olduğu için B1 atlamaları R'ye yakın değil). Ortalama atlama, strict, E/L/R:
  B1 2,84 / 2,90 / 4,89; B2 3,16 / 3,20 / 5,07; §5.9 3,40 / 3,55 / 5,20 (B1'in 1,20 / 1,22 / 1,06 katı).
  λ2 = 0 ile §5.9 B1'in 1,09 / 1,10 / 1,00 katı: kalan ~0,5 atlama PRR teriminden gelir (−log PRR iyi bağlantılarda
  ≈ 0, atlama başına bedel taşımaz; güvenilirlik için bilinçli). Düzeltme öncesi (d²/R² ve normalize ETX):
  §5.9 7,58 / 10,15 / 7,00; B2 4,13 / 4,03 / 6,40 (`route_stats_seed1_before.csv`, kod 8650d57).
  Yeni PRR eğrisiyle (§5.18a, C.1): atlama B1 2,84 / 2,90 / 4,89; B2 3,11 / 3,10 / 5,04; §5.9 3,31 / 3,48 / 5,09.
  Uçtan uca PRR (frame) B1 0,46 / 0,65 / 0,24; B2 0,87 / 0,83 / 0,50; §5.9 0,92 / 0,93 / 0,51 (eski eğri:
  `route_stats_seed1_prr_legacy.csv`).
  Ek atlama başına gecikme terimi (yalnızca E için) M5–M6 gecikme ölçümlerinden sonra, veriyle karar verilir.
- B2: cost(u,v) = ETX(u,v) + π6 · depletion(u), ETX = 1/PRR (PRR_min'e kırpılmış), ETX NORMALİZE EDİLMEZ.
  MRHOF (RFC 6719) yol maliyetini ETX toplamı olarak alır ve her atlama en az 1 maliyet taşır; ilk sürümdeki
  (ETX−1)/(ETX_max−1) normalizasyonu bu atlama başı bedeli siliyordu (iyi bağlantılarda ~0,0005/atlama; B2 4–6 atlama).
- B1: kenar maliyeti = 1 (atlama sayısı)
- Testler: (a) enerji terimi tek başına (λ2 = λ3 = 0) aynı doğrultuda tek 40 m atlamayı iki 20 m atlamaya,
  tek 50 m atlamayı üç 16,7 m atlamaya tercih eder; (b) B2'de her kenarın maliyeti ≥ 1; (c) H, en ucuz yolun
  atlama sayısından farklı olabildiği bir küçük çizgede BFS değerini verir; (d) bypass yalnızca root'a yol
  yokken ve edge router'a yol varken devreye girer.
- Dijkstra, topoloji alt çizgesinde, TERS yönde tek kaynaklı:
  edge router'dan -> tüm adayların H ve C değerleri; root'tan -> tüm sensörlerin yolları.
- `relay_mode: {strict, shared}`, varsayılan strict (makaleye sadık: yol yalnızca kendi topolojisinin alt
  çizgesinde). shared: yol fiziksel ağda aranır, diğer topolojilerin düğümleri yalnızca aktarıcıdır; root
  seçimi ve politika yine kendi topolojisine aittir; aktarıcı düğümde paket kendi sınıfının π1/π2 kuralıyla
  kuyruğa girer. shared YALNIZCA ablasyon/katkı (ayrık vs örtüşen bölümleme) ve E0 içindir.

### 5.10 Kapalı döngü simülasyon
Her topoloji için, tetikleyici geldiğinde (§5.18):
1. Ölç: canlı adayların özellik vektörleri
2. Karar: engine skor -> rank -> root önerisi
3. Uygula: controller root/yolları günceller (histerezis kuralıyla)
4. İlet: trafik üretimi ve iletim sürekli devam eder; enerji, kuyruk, kayıp güncellenir
5. Geri besle: metrikler toplanır

### 5.10a Simülasyon çekirdeği — `simulation.py` (M5)
- **Olay güdümlü** (`heapq`); eşzamanlı olaylarda deterministik sıra (zaman, olay türü önceliği, sıra no).
- **MAC nedenselliği:** taşıyıcı algılama kararı, algılama anında başlamış iletimlere göre verilir. Hiçbir düğüm
  kanalı gelecekteki bir aralık için önceden alıp, daha önce algılama yapacak bir düğümün önüne geçemez
  (fonksiyon çağrı sırası ≠ fiziksel zaman sırası; AIFS önceliği ancak böyle doğru çalışır).
- **Kuyruk:** düğüm başına sınıf kuyruğu, kapasite π9 (B1-plain: 8); dolu kuyrukta yeni paket düşer.
- **Servis:** düğüm boşta ve kuyruğu doluysa baş paketin sonraki atlaması O ANKİ yönlendirme tablosundan alınır
  (atlama atlama iletim; yol değişikliği kuyruktaki paketlere hemen uygulanır). Göndericinin sonraki paketi
  `RadioModel.next_packet_ready_s`'de hazır (§5.5; kalibrasyonla aynı kural).
- **Alıcı:** başarılı iletimde paket sonraki düğümün kuyruğuna MAC bitişi + işlem süresinde girer
  (işlem bileşeni atlama başına bir kez). Edge router havuzdur: teslim zamanı burada kaydedilir.
- **Kayıp nedenleri:** `queue_overflow`, `channel_access_failure`, `link_loss` (parça kaybı, denemeler tükendi),
  `no_route`, `node_dead` (ölen düğümün kuyruğundaki paketler), `in_flight_at_end`.
- **Enerji:** her parça denemesinde gönderici E_elec·b + ε_amp·b·d², alıcı E_elec·b (başarısız denemeler dahil).
  Edge router'ların enerjisi sınırsız. Enerji ≤ 0 → düğüm ölür, olay loglanır, topolojisinin yolları hemen
  yeniden hesaplanır.
- **Yol güncelleme:** bütün yöntemlerde topoloji başına π11'de bir ve yoldaki bir düğüm ölünce hemen. Root
  yalnızca dinamik yöntemlerde (§5.18) ya da root ölünce (§5.12) değişir. Root seçimi bir arayüzün arkasında:
  M5'te yalnızca sabit root; controller ve engine M9'da aynı arayüze bağlanır.
- **Zaman:** metriklere yalnızca t_created ≥ `warm_up_s` olan paketler girer; üretim `duration_s`'de durur;
  `drain_s` (varsayılan 5 s) boyunca yoldaki paketler tamamlanır, teslim edilmeyenler `in_flight_at_end`.
- **Korunum:** her sınıf için üretilen = teslim + Σ düşen (nedene göre) + in_flight_at_end (test edilir).

### 5.11 Engine arayüzü
Bütün yöntemler aynı arayüzü uygular (yalnızca engine değişir; ağ, trafik, metrik aynı):

```python
class ScoringStrategy(Protocol):
    name: str
    def score(self, features: NodeFeatures) -> ScoreOutput: ...  # score: yüksek = root için uygun
    def dynamic_root(self) -> bool: ...
```
`NodeFeatures` tanımı §5.14'te. `ScoreOutput`: score, confidence (opsiyonel), top_rule (opsiyonel).

### 5.12 Yöntemler

| Yöntem | Puanlama | Root | Yol maliyeti | Öğrenme | Histerezis | V-SDN politikası |
|---|---|---|---|---|---|---|
| B1-plain | yok | sabit | atlama sayısı | yok | — | YOK (tek FIFO kuyruk, sınıf önceliği yok) |
| B1 hop | yok | sabit | atlama sayısı | yok | — | var |
| B2 energy | yok | sabit | ETX + depletion | yok | — | var |
| B3 fuzzy_untrained | bulanık, uzman param. | dinamik | §5.9 | yok | var | var |
| NF-MTAR | bulanık, eğitilmiş | dinamik | §5.9 | var | var | var |

- B1-plain = "geleneksel RPL benzeri" referans; V-SDN politikalarının etkisini ayırmak için. Politika
  olmadığı için sınıflar arası fark yok: bütün sınıflar macMinBE 3, AIFS 0, tampon 8 paket (Tablo 1'in orta
  değeri), yeniden deneme limiti 3 (802.15.4 macMaxFrameRetries varsayılanı; π10'un bağlandığı parametre), tek FIFO kuyruk.
- Sabit root (B1-plain, B1, B2; `static_root`): topolojinin canlı ve edge router'a yolu olan düğümleri arasında
  edge router'a Öklid mesafesi en küçük olan; eşitlikte küçük id. Kural yöntemden bağımsızdır, bu yüzden
  sabit root'lu yöntemler aynı root'u kullanır ve aralarındaki fark yalnızca yol maliyetinden gelir.
  (En ucuz aday kuralı B1'de eşitlik verir — bütün 1 atlamalık adaylar maliyet 1 — ve root'u id sırasına bırakır.)
  Root ölürse aynı kuralla yenisi seçilir (baseline'ların yapay çöküşünü önleyen adillik kararı).

### 5.13 Metrikler — `metrics.py`
- PDR ve normalize throughput (iletilen/üretilen; sınıf bazında ve toplam) + mutlak throughput (kbit/s)
- Uçtan uca gecikme: ortalama, medyan, 90/95/99. yüzdelik, CDF (sınıf bazında)
- Gecikme bileşenleri (kuyruk / iletim / geri çekilme / işlem)
- Sınıf bazında ulaşılan airtime payı (π1 hedefiyle karşılaştırma)
- Toplam enerji; ağ ömrü FND ve HND
- QoS memnuniyet oranı (§5.7), sınıf başına, ısınma sonrası:
  (i) süre sınırı oranı = π3 içinde teslim edilen / üretilen;
  (ii) pencere oranı = π12 uzunluğundaki pencerelerden PDR ≥ π4 ve kayıp ≤ π5 olanların oranı (paket oluşturma
  zamanına göre pencereye atanır; paketsiz pencere sayılmaz).
  Not: normalize throughput = PDR ve kayıp = 1 − PDR olduğundan π4 ile π5 aynı büyüklüğün iki eşiğidir ve her
  sınıfta bağlayıcı olan π5'tir (E: PDR ≥ %99,9; L: ≥ %99; R: ≥ %95). Makaledeki tutarsızlık; raporda belirtilecek.
- Kayıp nedenlerine göre düşen paket sayıları (§5.10a); bypass edilen paket oranı (§5.4)
- Φ (makale Denk. 6'nın düzeltilmiş hali; küçük = iyi), ısınma sonrası, sınıf başına:
  Φ_t = α_t · D̄_t / π3_t  +  β_t · (1 − PDR_t)  +  γ_t · U_t ;  Φ = Σ_t Φ_t / 3
  D̄_t ortalama uçtan uca gecikme (teslim edilenler), π3'e bölünerek birimsizleştirilir (1 = süre sınırında);
  U_t = topoloji t'nin sensörlerinin harcadığı enerji / başlangıç enerjileri toplamı (kaynak kullanımı).
  Ağırlıklar yol maliyetiyle tutarlı: γ_t = π6_t, α_t = β_t = (1 − π6_t)/2.
  Makaledeki düzeltilenler: düğüm başına toplam N ile ölçekleniyordu (sınıf ortalaması alındı); D, L, U'nun birimleri
  farklıydı ve normalizasyonsuz toplanıyordu; α, β, γ verilmemişti.
- Root değişim sayısı (topoloji başına); root görevi yapmış düğümlerin enerji eğrileri (sıcak nokta analizi)
- Kopuk düğüm sayısı (bölümleme bağlantısallığı)
- Karar turu başına çalışma süresi (ms)

### 5.14 Bulanık çıkarım motoru — `engine/fuzzy.py`

**Sistem tipi:** Sıfırıncı dereceden Takagi-Sugeno (makalenin Denk. 12'si μ_Bk(y_k)=1 olduğu için
merkez-ortalama durulaştırıcıya indirgenir).

**Girdiler (`NodeFeatures`; hepsi sabit normalizasyonla [0,1]):**
| Girdi | Tanım | Terimler | Yön |
|---|---|---|---|
| x1 talep | Aynı topolojideki 2-atlama komşuluğunda üretilen trafik hızı / topoloji toplam trafik hızı | 5 | Yüksek = iyi |
| x2 kullanım | Radyo meşguliyet oranı: son W = 10 s'de düğümün gönderim + alım süresi / W (18 Kasım; önceki tanım anlık kuyruk doluluğuydu, verinin %99'unda 0 çıktı) | 5 | Yüksek = kötü |
| x3 tükenme | 1 − kalan_enerji / başlangıç_enerjisi | 5 | Yüksek = kötü |
| x4 link kalitesi | Topoloji içi komşulara ortalama PRR | 2 | Yüksek = iyi |
| x5 bağlantısallık | Topoloji içi komşu sayısı / 15, 1'de kırp | 3 | Yüksek = iyi |
`NodeFeatures` ayrıca edge router'a atlama mesafesini taşır (rank için). Normalizasyon fuzzy.py içinde.

**Üyelik fonksiyonu (makale Denk. 9; MATLAB gaussmf DEĞİL):** μ(x) = exp(−((x − c)/σ)²)
Eşit aralıklı merkezler, komşu terimler 0.5'te kesişir: σ = (Δ/2)/sqrt(ln 2)
- 5 terim: c = [0, .25, .5, .75, 1], σ ≈ 0.150
- 3 terim: c = [0, .5, 1], σ ≈ 0.300
- 2 terim: c = [0, 1], σ ≈ 0.601

**Kural tabanı:** 5×5×5×2×3 = 750 kuralın TAMAMI. Kural sonucu y_k uzman fonksiyonuyla:
- Terim indeksi -> iyilik g ∈ [0,1] (eşit aralıklı; "yüksek=kötü" girdilerde ters)
- y_k = 0.1 + 0.9 × Σ_i a_i · g_i ; a = {x1: 0.15, x2: 0.20, x3: 0.30, x4: 0.25, x5: 0.10} (config)

**Çıkarım:**
- w_k = Π_i μ_{i, term(k,i)}(x_i)          (çarpım t-normu, Denk. 11)
- f = Σ w_k y_k / Σ w_k                     (Denk. 12, sadeleşmiş)
- f_norm = clip((f − 0.1)/0.9, 0, 1)        (Denk. 13a)
- confidence = max_k w_k / Σ w_k            (Denk. 13b)

**Uygulama:** NumPy vektörize (750×5 kural-terim indeks tablosu), toplu değerlendirme.
`evaluate(features) -> FuzzyOutput(score, confidence, top_rule_index)`.
Kuralı insan okunur metne çeviren fonksiyon ("IF x1 is High AND ... THEN 0.82") — canlı demo için.
Opsiyonel `pruned=True`: bir girdinin tüm terimleri için aynı sonucu veren kuralları birleştir ("don't care").
Eğitim için PyTorch eşdeğeri (aynı matematik) `fuzzy.py` içinde veya ayrı sınıf olarak.

**Özellik ayrıntıları (M7'de seçildi, onaylandı):** "topoloji içi komşu" = aynı topolojideki canlı sensörler
(edge router komşu sayılmaz; yakınlığı H ve C taşır); x1'in 2-atlama komşuluğu düğümün kendisini içerir;
komşusu olmayan düğümde x4 = 0. Normalizasyon log uzayında (softmax(log w)); matematik aynı, σ küçükken 0/0'ı önler.
Bilinen sınırlılık: yoğun E elipsinde x1 ve x5 doyuyor, E skorları dar aralıkta (seed 1: 0,883–0,960); M9'da bakılacak.

**Makaledeki örnek kurallar (kalibrasyon raporu için; makale s. "Examples of selected rules"):**
- Kural 1: x1 VeryHigh, x2 High, x3 Low, x4 Good(=High), x5 High ⇒ 0,95
- Kural 47: x1 High, x2 Medium, x3 Medium, x4 Good(=High), x5 Medium ⇒ 0,78
- Kural 98: x1 Low, x2 VeryHigh, x3 VeryHigh, x4 Poor(=Low), x5 Low ⇒ 0,15
Not: Kural 1'de yüksek kullanım (x2 High) "Excellent", Kural 98'de çok yüksek kullanım "Poor"; makalenin kendi
kuralları x2'de tutarsız (eleştiri listesine). Bizim uzman fonksiyonumuzun bu üç kural için verdiği y_k raporlanır.

**Testler (tests/test_fuzzy.py):** üyelikler [0,1]; merkezde 1; komşular 0.5'te kesişir; monotonluk
(x3 artınca skor artmaz, x4 artınca azalmaz); kalibrasyon raporu (makalenin Kural 1/47/98 girdileri terim
merkezlerinde -> makalede 0.95/0.78/0.15; fark log'a, test başarısız olmasın); güven ∈ [1/750, 1].

### 5.15 B3 baseline — eğitilmemiş bulanık
§5.14 motoru başlangıç parametreleriyle; rank (§5.17) ve histerezis (§5.18) NF-MTAR ile aynı.

### 5.16 Nöral öğrenme — `engine/oracle.py`, `engine/trainer.py`

**Öğrenilen parametreler:** θ = {c, σ, y_k} (ANFIS tarzı; ayrı sinir ağı YOK).
Parametreleştirme: σ = softplus(s) + 1e-3 ; y_k = 0.1 + 0.9 · sigmoid(u_k)

**Hedef: kâhin etiketleri, çevrimdışı eğitim.** `oracle.py`, bir ağ durumu ve topoloji için her aday root r'ye:
1. Toplama kalitesi: topolojideki her sensörden r'ye §5.9 maliyetiyle Dijkstra; teslim = Π PRR,
   gecikme = Σ atlama gecikmesi tahmini; sensör trafik hızlarıyla ağırlıklı ortalama.
2. Dayanıklılık: r'nin kalan enerjisi / (r root olduğunda tahmini tüketim hızı).
3. Skor = 0.4·teslim + 0.3·(1 − gecikme_norm) + 0.3·dayanıklılık_norm (config);
   aynı durumdaki adaylar arasında min-max ile [0.1, 1.0].
NOT: Kâhin root -> edge router yolunu İÇERMEZ (o kısım rank'taki H ve C'de).

**Veri üretimi** (`experiments/build_training_data.py`): B1 veya B3 ile simülasyon, her K saniyede ağ durumu
kaydı (ömür sonuna kadar); her durum × topoloji × aday için (5 özellik, kâhin skoru); birden çok seed.
Eğitim/doğrulama ayrımı **SEED BAZINDA** (veri sızıntısı önlemi).

**Kayıp:** E = (1/2N) Σ (y_oracle − f)² + (λ/2) Σ (θ − θ0)²   (θ0 = §5.14 uzman başlangıcı)
`reg_mode: {anchored, zero_l2, none}`, λ config (varsayılan 1e-3).

**Optimizasyon:** SGD, momentum 0.9; η(epoch) = 0.01·exp(−epoch/500); erken durdurma;
çevrimiçi ince ayar opsiyonel (η_min = 5e-4). Model -> `results/models/<run_id>.json`.

**Değerlendirme (doğrulama):** MSE, Spearman, top-1 uyumu, pişmanlık (kâhin_en_iyi − kâhin_seçilen),
terim sırası bozulmaları (komşu c'lerin sırası bozulan çift sayısı), öğrenme eğrisi. B3 ve eğitilmiş için.

**Testler:** ∂f/∂y_k = w_k/Σw elle hesap vs autograd; σ > 0, y_k ∈ [0.1,1]; bir düğümün enerjisi düşünce
kâhin skoru artmamalı.

### 5.17 Rank ve root seçimi — `engine/rank.py`
R(v) = w1·(1 − f_norm(v)) + w2·H(v)/H_max + w3·C(v)/C_max ; r* = argmin R
- (1 − f): makaledeki işaret hatası düzeltmesi
- H: v'den edge router'a EN AZ atlama sayısı (topoloji alt çizgesinde BFS). En ucuz yolun atlama sayısı DEĞİL:
  H topolojik yakınlığı, C maliyeti taşır; ikisi aynı yoldan türetilirse w2 ve w3 terimleri aynı bilgiyi iki kez sayar.
- C: v'den edge router'a en ucuz yolun §5.9 maliyeti (ters yönlü Dijkstra'dan)
- H_max, C_max: o turdaki adaylar arasında en büyük
- Topolojiye özgü sabit ağırlıklar (config): E (0.4, 0.4, 0.2); L (0.5, 0.3, 0.2); R (0.6, 0.2, 0.2)
- Adaylar: topolojideki canlı ve edge router'a yolu olan düğümler
- Her aday için (R, f_norm, güven, H, C) loglanabilir

### 5.18 Yeniden değerlendirme ve root değiştirme — `controller.py`
Tetikleyiciler (herhangi biri):
1. Periyodik: π11 doldu
2. Trafik: herhangi bir sınıfta |λ(t) − λ(t−Δt)| / max(λ(t−Δt), ε0) > τ_traffic (varsayılan 0.3)
   Uygulama (18 Kasım, `controller.TrafficMonitor`): λ sınıf başına kayan pencerede (Δt = 10 s, 1 s'de bir kontrol,
   nedensel: yalnızca o ana kadar oluşan paketler); tetiklenen sınıfın topolojisi yeniden değerlendirilir, değiştirme
   kuralı periyodikle aynı; sınıf tetiklendikten sonra Δt boyunca yeniden tetiklenmez; yalnızca dinamik root'lu
   yöntemlerde. **Sapma (onaylandı):** ayrıca Poisson anlamlılık koşulu |n(t) − n(t−Δt)| > z·sqrt(n(t) + n(t−Δt)),
   z = 3 (config; 0 = saf formül). Gerekçe (gerçek izler, 3 seed × 600 s): saf formül durağan trafikte gürültüyle
   tetikleniyor (kritik olmayan sınıf yük 0,25 / 0,5 / 1'de koşu başına ~41 / 25 / 15; kritik ~8 yük 0,25'te);
   z = 3 ile durağan trafikte sınıf başına ~1, epizotlu kritik tetiklemeler değişmiyor (24 / 18 / 7).
   Not: sınıf düzeyinde tek bir epizot (+10 paket/s) 150 düğümde τ'nun altında kalır (kritik toplam ~56–90 paket/s);
   tetiklemelerin çoğu çakışan epizotlardan. Ayrıca controller'ın x1'i nominal hızlarla hesaplandığı için tetikleme
   kararı x1 üzerinden değil, o anki kuyruk/enerji/yol durumu üzerinden etkiler.
3. Root sağlığı: root öldü VEYA tükenme > 0.9 VEYA edge router'a yolu yok (makalede YOK; eklendi)

Değiştirme kuralı:
- Root sağlığı tetikleyicisi: r* hemen seçilir (marj/bekleme atlanır)
- Aksi halde değiştir ⇔ R(current) − R(r*) > ε VE son değişiklikten ≥ min_dwell VE
  (confidence_gate kapalı VEYA güven(r*) ≥ conf_min)
- Varsayılan: ε = 0.2 (18 Kasım, K9 sonucu; önceden 0.05), min_dwell = 2 × π11, confidence_gate = false
- Her root değişimi loglanır (zaman, topoloji, eski/yeni, R farkı, tetikleyici): `root_changes` satırında
  reason (olay: initial / periodic / traffic:<sınıf> / death:<düğüm>), trigger (periodic / traffic / root_health /
  node_death), rule (hysteresis / dead_or_no_edge_path / depletion / dead_root / static_reselect / no_candidate), delta_R
Ablasyon bayrakları: ε ∈ {0, 0.02, 0.05, 0.1, 0.2}, confidence_gate, root_health_trigger.

### 5.18a Çalışma noktası kalibrasyonu (M6)
M5 ilk koşularında (B1, seed 1) varsayılan nokta çöktü: FND 90–130 s (root iki aşamalı yolun hunisi olduğu için
topolojinin bütün trafiğini taşıyıp ilk ölüyor; raporda sıcak nokta bulgusu), kritik olmayan PDR ~0,07, B1'de
atlama başına PRR ~0,64. Sırayla, her adım bir öncekinin sonucuyla:
1. **PRR eğrisi:** lojistik PRR(d) = 1/(1+exp((d − d50)/s)); d50 = 0,9·R (45 m), s öyle ki PRR(0,6·R) ≥ 0,98
   (s = 3,5 → PRR 30/35/40/45/50 m ≈ 0,99/0,95/0,81/0,50/0,19). Gerekçe: COOJA UDGM menzil içinde neredeyse
   kayıpsız; kayıplar menzil kenarındaki geçiş bölgesinde. Eski eğri duyarlılık noktası olarak config'te kalır.
   Değişiklikten sonra route_stats yeniden koşulur ve §5.9'daki ölçülen değerler güncellenir.
2. **Başlangıç enerjisi (E1–E5 için):** {5, 10, 20, 50} J içinden, B1 yük 2,0'da 5 seed'in hepsinde FND > süre olan
   en küçük değer. E1 QoS'u ölçer, ölümler karışmamalı; tükenme yine değişir (x3 anlamlı kalır). E8 ayrı (0,5 J).
3. **Yük ızgarası:** B1 yük 1,0'da sınıf PDR'leri hep > 0,98 ise ızgara {1, 2, 4}; herhangi bir sınıfta < 0,80 ise
   {0,25, 0,5, 1}; aksi halde {0,5, 1, 2}. Trafik tanımları (§5.6) değişmez.
Kalibrasyon B1 ile yapılır (yöntemlerden bağımsız olsun); sonuç results/tables/m6_calibration.csv.
**Sonuç (16 Kasım):** başlangıç enerjisi 20 J (10 J'de 4/5 seed'de ölüm); yük ızgarası {0,25, 0,5, 1}
(B1 yük 1,0'da düzenli PDR 0,31). Raporlanacak bulgular: (i) kritik olmayan PDR yükten bağımsız (B1 ~0,16,
B2 ~0,45): 12 parçalı paket × ~5 atlama × az yeniden deneme → yapısal bağlantı kaybı; (ii) V-SDN politikası
(B1 vs B1-plain) kritik PDR'yi artırıyor ama AIFS gecikmesi ve π10 = 1 yüzünden Φ'de B1-plain önde;
(iii) kritik sınıfta π3 = 25 ms en iyi durumda bile sağlanamıyor (B2 yük 0,25: ort. 35 ms, süre sınırı oranı 0,55).

### 5.19 Deneyler — `experiments/`

**Genel düzen:**
- Bütün yöntemler aynı ağ, trafik ve seed'lerle. Seed listesi config'de.
- Isınma süresi (`warm_up_s`, varsayılan 60 s) metriklerden hariç.
- Her koşu `results/tables/runs.csv`'ye bir satır (run_id, deney, yöntem, seed, parametreler, metrikler).
  Paket logu (opsiyonel parquet): oluşturma/teslim zamanı, sınıf, atlama sayısı, gecikme bileşenleri, kayıp nedeni.
- Ana karşılaştırmada B1, B2, B3, NF-MTAR aynı V-SDN bölümlemesi ve zamanlamasını (π1, π2, π9, π10) paylaşır;
  fark yalnızca root/yol/puanlama. B1-plain politika etkisini ayırmak için.

**E0 — Bağlantısallık analizi (ayrık bölümlemenin bedeli; makalede tartışılmamış):**
- r_placement ∈ {uniform, region} × 30 seed, `enforce_partition_connectivity: false` (yeniden üretim yok)
- Topoloji başına kopuk sensör sayısı (ort / min / max), kopukların fiziksel yolu olanların oranı,
  alt çizge ortalama derecesi; region modunda ayrıca zorunlu yeniden üretimdeki deneme sayısı (ort / max)
- Opsiyonel (router.py sonrası): uniform yerleşimde strict vs shared ile R sınıfı PDR'si (kısa koşu, 10 seed)
- Çıktı: results/tables/e0_connectivity.csv; results/figures/e0_topology_uniform_vs_region.png (yan yana)

**E1 — Trafik türüne göre throughput/PDR/gecikme (makale Şekil 4a, 5a, Tablo 4) [ANA TEKRAR DENEYİ]:**
- N = 150, 300×300 m, simülasyon 600 s, 30 seed
- load_multiplier ∈ {0.5, 1.0, 2.0}
- Yöntemler: B1-plain, B1, B2, B3, NF-MTAR
- Çıktı: sınıf bazında ortalama ± %95 GA; dağılım histogramları, CDF, yüzdelikler (Şekil 4d–e, 5c–e eşdeğeri)

**E3 — Atlama sayısına göre gecikme (Şekil 6d):** Ek koşu yok; E1 paket loglarından atlama sayısına göre
gruplanmış gecikme ve atlama başı eğim (ms/atlama).

**E2 — Ölçeklenebilirlik (Şekil 6b):** N ∈ {20, 50, 100, 150, 200}; YOĞUNLUK SABİT:
alan kenarı = 300·sqrt(N/150) m; 20 seed; load_multiplier = 1.0; yöntemler: B1-plain, B1, B3, NF-MTAR.

**E8 — Ağ ömrü (Tablo 4):** başlangıç enerjisi 0.5 J (makul sürede ölüm için), FND ve HND'ye kadar;
15 seed; yöntemler: B1, B2, B3, NF-MTAR. Root görevli düğümlerin enerji eğrileri kaydedilsin.

**E4 — Paket boyutu (Şekil 6c, opsiyonel ama önerilir):** kritik paket boyutu ∈ {64, 128, 256, 512, 1024} B; 20 seed;
gecikme–boyut eğimi (ms/bayt); teorik tek atlama eğimi 8/250000 s = 0.032 ms/bayt ile karşılaştır.

**E5 — Root arıza enjeksiyonu (makalenin motivasyon senaryosu; makalede TEST EDİLMEMİŞ):**
- t = 300 s'de her topolojinin o anki root'u zorla öldürülür (enerji = 0)
- Yöntemler: B1 (arıza anında yeni sabit root), NF-MTAR (root_health_trigger açık),
  NF-MTAR-paper (root_health_trigger kapalı: ölü root yalnızca sonraki periyodik/trafik tetikleyicide fark edilir;
  R(ölü root) = ∞; min_dwell kuralı geçerli)
- Ölü root kuralı (18 Kasım): ölü root, fark edildiği İLK karar turunda min_dwell'den bağımsız değiştirilir
  (ölü root'u tutmak seçenek değildir; min_dwell yalnızca canlı root'lar arası geçişi sınırlar). Fark edilme anı:
  root_health_trigger açıkken ölüm anı; kapalıyken sonraki periyodik/trafik turu. Tetikleyici kapalıyken ölüm
  anında yollar YENİDEN HESAPLANMAZ (makaledeki controller yalnızca tetikleyicilerde hareket eder): tablolar sonraki
  tura kadar eski kalır, ölü düğüme yönelen paketler `node_dead` olarak düşer. Tetikleyici açıkken §5.10a geçerli.
- Ölçütler: topoloji başına kurtarma süresi (arızadan sonra ilk başarılı uçtan uca teslim), arıza penceresinde
  (300–330 s) kayıp paket sayısı, pencere PDR'si
- 30 seed; canlı demoda da kullanılacak (tek tuşla root öldürme)

**Makale karşılaştırması** (`experiments/analysis/paper_comparison.py`):
`configs/paper_reference.yaml`'daki değerlerle `results/tables/paper_comparison.csv`:
metrik | makale (NF-MTAR, RPL) | bizim (NF-MTAR, B1-plain) | göreli iyileşme (makale / bizim) | trend uyumu.
paper_reference.yaml içeriği:
- Throughput % (kritik/düzenli/kritik olmayan): NF-MTAR 95.2/87.3/78.9; RPL 71.4/68.2/62.1
- Gecikme ms: NF-MTAR 18.4/45.2/89.7; RPL 67.3/94.8/156.2
- Tablo 4: NF-MTAR throughput 94.3, gecikme 18.4, PDR 98.7, QoS 97.3; TSFIS-GWO 86.4/38.9/97.2/93.8
- Ölçeklenebilirlik (NF-MTAR, ms): 20→12, 50→15, 100→20, 150→24, 200→28
- Atlama (ms): NF-MTAR 1→8, 2→12, 3→16, 5→24, 10→42; RPL 1→28, 2→48, 3→72, 5→120, 10→200
- Paket boyutu (NF-MTAR, ms): 64→9, 128→13, 256→17, 512→23, 1024→29

**İstatistik:** Bütün yöntemler aynı seed'lerle koştuğu için gözlemler EŞLEŞTİRİLMİŞTİR (seed = blok).
- İkili karşılaştırma: eşleştirilmiş t-testi + Wilcoxon işaretli sıralar testi; etki büyüklüğü d_z
  (fark ortalaması / fark std) ve %95 GA
- Çok gruplu: Friedman testi (tekrarlı ölçüm; normallik/eşit varyans gerekmez)
- Çoklu karşılaştırma: Holm–Bonferroni
- Tablolarda birlikte: ortalama fark, %95 GA, düzeltilmiş p, etki büyüklüğü, n
- Tutarlılık kontrolü (makalede bulunan hatalara düşmemek için): raporlanan t = fark/SE; etki büyüklüğü t ve n
  ile tutarlı; test istatistikleri teorik aralıklarında
- Not: anlamlılık yalnızca seed'ler arası değişkenliği ölçer; model geçerliliği (fiziksel tutarlılık) ayrıca tartışılır

**Grafikler (results/figures/):** e1_throughput_by_class, e1_latency_by_class, e1_latency_cdf,
e1_latency_percentiles, e3_latency_vs_hops, e2_scalability, e8_lifetime, e8_root_energy, e4_packet_size,
e5_root_failure, training_curves.

### 5.20 Özgün katkı — K1: yorumlanabilirliği koruyan eğitim (SEÇİLDİ, 16 Kasım 2026)
**Soru:** Makale bulanık sistemin yorumlanabilir olduğunu söylüyor ama geri yayılımdan sonra bunun korunup
korunmadığını hiç ölçmüyor. Eğitim terimlerin anlamını bozuyor mu, korumanın performans bedeli ne?
**Koşullar (E9):** reg_mode ∈ {anchored, zero_l2, none}; anchored ve zero_l2 için λ ∈ {1e-4, 1e-3, 1e-2, 1e-1};
ayrıca B3 (eğitimsiz uzman). Her koşul 5 eğitim tekrarı (farklı başlangıç karıştırma seed'i), aynı veri ve seed bazlı ayrım.
**Yorumlanabilirlik ölçütleri** (`engine/interpretability.py`):
- Terim sırası bozulması: komşu merkezlerin sırası bozulan çift sayısı (her girdi için)
- Kapsama: [0,1] üzerinde max_terim μ(x)'in en küçüğü (1000 nokta); < 0,5 ise boşluk var
- Ayırt edilebilirlik: komşu terimlerin kesişim yüksekliği (çok yüksek = iki terim aynı anlamda)
- Sonuç monotonluğu ihlali: tek girdide komşu terimle farklılaşan kural çiftlerinden y_k değişimi uzman
  yönüne (§5.14 "Yön") ters olanların oranı
- Uzmandan sapma: ortalama |Δc|, |Δσ|, |Δy|
**Performans ölçütleri:** doğrulama MSE, Spearman, top-1, pişmanlık (§5.16); ağda E1'in orta yükünde 30 seed
(her mod için doğrulama pişmanlığına göre seçilen en iyi λ; B3 ve NF-MTAR-anchored ile birlikte).
**Çıktı:** pareto şekli (x: yorumlanabilirlik ihlali, y: pişmanlık), λ eğrileri, terim şekillerinin
önce/sonra çizimi (girdi başına), örnek kuralların önce/sonra metni. results/tables/e9_*.csv, results/figures/e9_*.png.
**Destekleyici:** (K3) girdi ablasyonu — her girdiyi sırayla "don't care" yap (o girdinin bütün terimleri 1),
çevrimdışı ölçütler + orta yükte 10 seed; (K9) ε ∈ {0, 0.02, 0.05, 0.1, 0.2} ve confidence_gate, orta yükte 10 seed;
ölçüt root değişim sayısı, PDR, gecikme.
NF-MTAR ana yöntemi = anchored, λ doğrulama pişmanlığına göre seçilir (seçim kuralı önceden sabit).

### 5.21 Teslim sonrası durum (16 Kasım 23:59 teslim edildi) ve sunuma kadar plan
**Teslim edilen:** rapor (9 s.) ve sunum (14 slayt) PDF, repo `aefc282`. Sunum/savunma tarihi henüz belli değil.
**Elde edilen sonuçlar (raporda):**
- M9 minimal: rank + periyodik ve root sağlığı tetikleyicisi + ε histerezisi. TRAFİK TETİKLEYİCİSİ YOK (§5.18 madde 2).
- E1-10 (seed 1–10, yük {0,25, 0,5}, B1/B2/B3/NF-MTAR): B3, B1'i her sınıfta PDR'de anlamlı geçiyor; B2'yi geçemiyor.
- E5-lite (3 seed): root sağlığı tetikleyicisiyle kurtarma ~ms; pencere PDR farkı yol maliyetinden.
- E9-lite + λ taraması (4/1/1 seed veri, 2 tekrar): anchored λ = 1e-2 en iyi denge (pişmanlık 0,360 < none 0,381;
  sıra bozulması 0; kesişim 0,52; monotonluk ihlali %0,9 vs none %19); zero_l2 her λ'da en kötü.
  Açık sorunlar: kapsama bütün eğitilmişlerde çöküyor (σ daralıyor); top-1 = 0 her koşulda; veride x2, x3 neredeyse sabit.
- Eğitilmiş NF-MTAR (anchored 1e-2) ağda: root değişimini B3'e göre azaltıyor ama Φ'de B3, B1, B2'den kötü.
- K9 (B3, yük 0,5, seed 1–5): ε 0,05 → 0,2 root değişimi 58 → 0,6; düzenli PDR 0,83 → 0,88; Φ 0,583 → 0,536.
  Güven kapısı (0,3) etkisiz.
**Kararlar (18 Kasım):**
- Varsayılan ε = 0,2 (K9 sonucu). ε seed 1–5'te seçildiği için bundan sonraki değerlendirmeler YENİ seed'lerle
  (11 ve sonrası) yapılır; seed 1–10 sonuçları "geliştirme" kümesi sayılır (test kümesine ayar yapmamak için).
- Eğitim verisi zenginleştirilir: x2 ve x3'ün değişmesi için düşük başlangıç enerjisi (ör. 2 J) ve uzun koşu (ömür
  sonuna kadar ya da 1800 s), üç yük birlikte, B1 ve B3 ile; en az 20 seed (14/3/3 seed bazlı ayrım). Kâhin değişmez.
- Top-1 = 0 teşhisi: kâhinin en iyi adayının özellik vektörü ile modelin seçtiğinin karşılaştırması; kâhin skorunun
  hangi bileşeninin (teslim, gecikme, dayanıklılık) baskın olduğu; 5 girdinin kâhini ne kadar açıklayabildiği
  (ör. girdilerden kâhin skoruna basit bir regresyon/ağaç ile üst sınır R²). Sonuç raporlanır; kâhin değiştirilecekse sorulur.
- Kapsama sorunu için seçenek (önce sor): σ'ya alt sınır (ör. başlangıç σ'nın %50'si) ya da kapsama cezası.
**Sunuma kadar öncelik sırası:**
P0 Repo: report/report.pdf, presentation/presentation.pdf (öğrenci ekler), trafik tetikleyicisi, testler, CLAUDE.md.
P1 Katkı: zengin veri → tam E9 (λ ∈ {1e-3, 3e-3, 1e-2, 3e-2, 1e-1} × 3 mod × 5 tekrar) → seçilen modelle NF-MTAR ağda.
P2 E1 tam: 5 yöntem × 3 yük × 30 seed (seed 11–40), ε = 0,2; stats + paper_comparison.
P3 E5 tam (30 seed; B1, NF-MTAR, NF-MTAR-paper = root sağlığı tetikleyicisi kapalı), E8 ömür, E2, E4.
P4 Canlı demo scripti: bulanık skor + baskın kural; tek komutla root öldürme ve yeniden seçim logu.

### 5.22 Teşhis sonuçları ve kararlar (18 Kasım, P1 ilk yarı)
**Veri:** zengin veri (seed 101–120, 2 J, ≤ 1800 s, 3 yük, B1+B3): 1,94M satır, 41.974 grup. x3 artık değişiyor
(grup içi std 0,013 → 0,148); x2 (anlık kuyruk doluluğu) satırların %99'unda 0 → tanım değişti (§5.14, radyo meşguliyeti).
**Top-1 teşhisi:** kâhin varyansının %51'i gecikme, %41'i dayanıklılık, %8'i teslim bileşeninden; grup içi min-max
normalizasyonu küçük farkları tam aralığa yayıyor. Kısıtsız modeller (HistGB/RF) bile x1–x5'ten kâhinin ancak
R² ≈ 0,33–0,38'ini açıklıyor; doğrulama pişmanlığı: B3 0,216, eğitilmiş 0,223, HistGB 0,251, HistGB + grup bağlamı 0,192,
rastgele 0,403. **Bulgu: uzman bulanık sistem (B3), beş girdinin taşıdığı bilginin tavanına zaten yakın; öğrenmenin
kazanabileceği alan küçük.** Raporda ve savunmada kullanılacak (makalenin büyük öğrenme kazancı iddiası bu girdilerle
olası görünmüyor; öğrenme hedefi tanımlanmadan değerlendirilemez).
**Kararlar:**
- Kâhin DEĞİŞMEZ (önceden tanımlandı). Duyarlılık: sabit ölçekli kâhin (gecikme/π3, dayanıklılık/ufuk, ikisi [0,1]'e
  kırpılmış; grup içi min-max yok) yalnızca seçilen koşullar için çevrimdışı ikinci etiket olarak.
- Değerlendirme: ANA ölçütler pişmanlık ve Spearman; yardımcı: top-1 ve "yakın-en-iyi oranı" (seçilen adayın kâhin
  skoru ≥ en iyi − 0,05). λ seçimi doğrulama pişmanlığıyla (önceden sabit).
- Kapsama: kayba menteşe cezası eklenir (ε-tamlık koşulu, ε = 0,5):
  L_cov = γ_cov · Σ_girdi mean_{x∈ızgara(201)} max(0, 0,5 − max_j μ_j(x))², γ_cov = 1 (config). Koşul sağlanınca 0.
  Yeni mod: anchored+cov. σ alt sınırı seçilmedi (merkezler sabitken bile kapsamayı ancak ~0,06'da garanti eder).
- E9 koşulları güncellendi: {none, zero_l2, anchored, anchored+cov}; λ ∈ {1e-3, 3e-3, 1e-2, 3e-2, 1e-1} (none hariç);
  3 tekrar; eğitim 200k satırlık sabit alt örnekle; doğrulama ve test tam küme (parçalı değerlendirme).
- NF-MTAR ana modeli (önceden sabit kural): anchored+cov, λ = doğrulama pişmanlığı en küçük olan.
- x2 tanımı değişti → B3 ve NF-MTAR'ın 18 Kasım öncesi sonuçları geliştirme sonucu sayılır; resmi sonuçlar seed 11+ ile.
- Gelecek çalışma notu: grup bağlamı (adayın grup içindeki göreli değeri) R²'yi 0,38 → 0,49'a çıkarıyor; göreli
  girdiler bulanık motor için ayrı bir tasarım, bu projede uygulanmayacak.

### 5.23 Tam E9 sonuçları ve kararlar (19 Kasım)
**Sonuçlar** (test seed'leri 118–120; λ yalnızca doğrulama pişmanlığıyla seçildi; 3 tekrar):
| Koşul | λ | Test pişmanlığı | Spearman | Kapsama | Sıra boz. | Monotonluk ihlali |
|---|---|---|---|---|---|---|
| B3 | — | 0,217 | 0,522 | 0,501 | 0 | %0 |
| none | — | 0,197 ± 0,004 | 0,652 | 0,000 | 0,33 | %22,7 |
| zero_l2 | 1e-3 | 0,207 ± 0,024 | 0,646 | 0,000 | 4,0 | %7,2 |
| anchored | 1e-2 | 0,199 ± 0,009 | 0,625 | 0,060 | 0 | %1,0 |
| anchored+cov (NF-MTAR ana) | 1e-3 | 0,194 ± 0,001 | 0,639 | 0,466 | 0 | %2,8 |
- **K1 ana bulgu:** anchored+cov − anchored: Δ pişmanlık −0,005 ± 0,010 (gürültü içinde), Δ kapsama +0,405.
  Aynı λ'da (1e-3…1e-1) Δ pişmanlık −0,004…+0,018. Kapsama koşulu neredeyse bedelsiz korunuyor.
- **Öğrenme kazancı küçük:** B3'e göre test pişmanlığı −0,02, Spearman 0,52 → 0,64; yakın-en-iyi oranında kazanç yok
  (§5.22 "uzman tavana yakın" bulgusunu doğruluyor).
- **Kâhin duyarlılığı:** iki etiket grup içinde Spearman 0,94 ile benzer sıralıyor ama en iyi aday %65'te aynı.
  Sabit ölçekli etiketle yeniden eğitimde none %13 kazanıyor, anchored+cov B3 düzeyinde kalıyor: uzmana bağlamak,
  etiket uzmandan farklı bir şey istediğinde öğrenmeyi sınırlar (anchored'ın bedeli; raporda tartışılacak).
  Dayanıklılık ufku H = 1800 s (veri koşu süresi; Claude Code varsayılanı, onaylandı).
- **Doğrulama–test uyumu zayıf** (3 doğrulama seed'i): zero_l2 doğrulamada en iyi (0,165), testte kötü (0,207);
  anchored λ = 3e-2 testte en iyi (0,161) ama seçilmedi. Önceden sabit kural korunur; raporda sınırlılık olarak yazılır.
- **Kapsama ölçütünün zayıflığı:** anchored ve anchored+cov'da x3'ün VeryLow terimi [0,1] içinde fiilen kayboluyor,
  boşluğu Low genişleyerek kapatıyor; kapsama bunu yakalamıyor. → 6. yorumlanabilirlik ölçütü eklenir:
  **kayıp terim sayısı** = [0,1] ızgarasında hiçbir noktada en yüksek üyeliği vermeyen (baskın olmayan) terim sayısı.
  Kayıtlı modellerden çevrimdışı hesaplanır (yeniden eğitim yok).
- **x2 ölçeği:** yeni x2 değişiyor ama küçük (ort. 0,021, p95 0,077); sabit [0,1] normalizasyonunda çoğu VeryLow'a düşüyor.
  KARAR: değiştirilmez (yeniden veri + yeniden eğitim ~4 saat; öğrenme kazancı zaten küçük). Sınırlılık ve gelecek
  çalışma: veri temelli ölçek (ör. p99) ya da öğrenilen merkezlerin x2'yi veri aralığına taşıyıp taşımadığının analizi.

### 5.24 Kayıp terim analizi ve kararlar (14 Aralık)
**Bulgu (`e9_lost_terms.csv`):** kaybolan terimler verisi OLMAYAN değil, verisi EN YOĞUN olan sınır terimleri:
x2 VeryLow (eğitim verisinin %97'si bu terimin bölgesinde), x3 VeryLow (%62), x4 High (%99), x5 High (%56).
Bütün eğitilmiş koşullarda (none, zero_l2, anchored, anchored+cov) aynı örüntü: terimin merkezi [0,1] dışına
kayıyor (x2/x3 VeryLow c ≈ −0,06…−0,32; x4/x5 High c ≈ 1,1…1,26), σ daralıyor, komşu terim genişleyip bölgeyi
devralıyor (absorbed_share ~%86–100). Yorum: veri tanım aralığının ucuna yığıldığında model, sınır terimini aralığın
dışına taşıyıp dar bir "kenar" fonksiyonu gibi kullanarak yoğun bölgede ince ayrım yapıyor; terim dilsel anlamını
yitirip bir taban fonksiyonuna dönüşüyor. Anchored cezası küçük λ'da (1e-3, 1e-2) bu kaymayı (|Δc| ≈ 0,07–0,1)
durdurmaya yetmiyor; kapsama cezası da yakalamıyor çünkü komşu terim kapsamayı sağlıyor.
(Önceki tahmin — "verisi olmayan bölgelerdeki terimler kayboluyor" — YANLIŞTI; tersi çıktı.)
**Karar:** K1'e bir koşul daha eklenir (ağ deneylerinden SONRA, çevrimdışı): **anchored+cov+bounds** — sınır
terimlerinin merkezleri tanım aralığının uçlarına sabitlenir (ilk terim c = 0, son terim c = 1; iç merkezler
[0,1]'e kırpılmış parametreleştirme, ör. sıralı ve sigmoid tabanlı). Yorumlanabilir bulanık modellemede yaygın
"uç terimler aralığın uçlarında" kuralı. λ ∈ {1e-3, 3e-3, 1e-2, 3e-2, 1e-1} × 3 tekrar, aynı veri ve seçim kuralı.
Beklenen: kayıp terim 0'a iner; bedeli pişmanlıkta ölçülür. NF-MTAR ana modeli DEĞİŞMEZ (anchored+cov, önceden
sabit); yeni koşul K1 ablasyonudur. Raporda ifade: "kapsama ve sıra korunuyor; terim kaybı ayrı bir kısıt
gerektiriyor; uç-merkez kısıtıyla bedeli şu kadar".

### 5.25 Resmi ağ sonuçları (E1, E3, E5, K3) ve K1-bounds; kararlar (14 Aralık)
**E1 (seed 11–40, n = 30):** eğitilmiş NF-MTAR her yükte Φ ve kritik PDR'de B3 ve B2'nin anlamlı biçimde gerisinde
(Φ farkı NF-MTAR − B3: +0,14 / +0,22 / +0,32; d_z ≈ 1). B1'i yük 0,25 ve 0,5'te PDR'de geçiyor. B3 ≈ B2 (yük 0,25
Φ 0,362 / 0,336). Makalenin "öğrenme ağı iyileştirir" iddiası tekrarlanmıyor.
**Teşhis:** ε = 0,2 ile root değişimi koşu başına ≤ 0,1 → dinamik yöntemler pratikte ilk seçtikleri root'ta kalıyor
(20 J'de tükenme yok, root döndürmenin gerekçesi yok); fark ilk root seçiminden. Yük 0,5'te edge router'a en yakın
düğümü seçme oranı E/L/R: B3 %63/83/27, NF-MTAR %33/57/10. Kâhin root → edge yolunu içermiyor (§5.16) → eğitilen
model edge'den uzak, toplama açısından merkezi düğümleri seçiyor. K3: x1 çıkarılınca çevrimdışı pişmanlık
0,19 → 0,50 ama ağ Φ'si iyileşiyor (−0,21). **Bulgu: kâhine göre ölçülen çevrimdışı pişmanlık ağ Φ'sini öngörmüyor;
öğrenme hedefi ağ amacıyla hizalı değilse öğrenme zarar veriyor** (makalenin tanımsız y_desired'ı ile doğrudan ilgili).
Kâhin düzeltmesi (root → edge yolunu ekleyen kâhin v2) bu projede YAPILMAZ; gelecek çalışma olarak raporlanır.
**E3:** kritik sınıfta atlama başına eğim B2/B3/NF-MTAR ~10–14 ms/atlama (makale ~3,8; RPL ~19).
**E5 (yük 0,5, n = 30):** root sağlığı tetikleyicisi ölü root'u ms içinde değiştiriyor; kapalıyken bir sonraki
periyodik turda (E 1 s, L 5 s, R 30 s): pencere PDR farkı +0,033 / +0,148 / +0,363 (Holm p ≤ 1e-5). Bu bekleme en
kötü durum (arıza periyot sınırında); rastgele arıza anında beklenen bekleme π11/2 — raporda belirtilir.
**K1-bounds:** uç merkez kısıtı kayıp terimi 3 → 0'a indiriyor, seçilen λ'da pişmanlık bedeli +0,002; ama kayma
başka biçimde sürüyor: x3 VeryLow/Low sivrilip ızgaranın %0,2'sinde baskın, Medium %63'ünde; komşu kesişim 0,997;
yakın-en-iyi 0,163 → 0,113. cov ve bounds modellerinde x4 Low terimi ızgaranın ~%92'sinde baskın (anlam kayması).
**Kararlar:**
- Üyelik fonksiyonlarına yeni yerel kısıt (en küçük genişlik, ayırt edilebilirlik sınırı) EKLENMEZ: her yerel kısıt
  modelin serbestliğini başka bir yoldan kullanmasıyla sonuçlanıyor (kayıp terim → sivrilme → anlam kayması).
  Bu örüntünün kendisi K1 bulgusu olarak raporlanır.
- 7. yorumlanabilirlik ölçütü: **baskınlık uyumu** = her terimin [0,1] ızgarasındaki baskınlık bölgesi ile uzman
  baskınlık bölgesinin IoU'su, terimler üzerinden ortalama (uzman = 1). Kayıp terimi (IoU 0), sivrilmeyi ve anlam
  kaymasını (x4 Low) tek ölçütte yakalar. Bütün E9 koşulları için çevrimdışı hesaplanır.
- Yeni E9 koşulu: **consequent-only** — c ve σ uzman değerlerinde sabit, yalnızca y_k öğrenilir (anchored L2,
  λ ∈ {1e-3, 1e-2, 1e-1}, 3 tekrar, aynı veri ve seçim kuralı). Üyelik fonksiyonları tanım gereği uzmanla aynı
  (bütün MF ölçütleri uzman değerinde); yalnızca monotonluk ihlali ve performans ölçülür. Soru: öğrenme kazancının ne
  kadarı sonuçlardan, ne kadarı üyelik fonksiyonlarından geliyor? NF-MTAR ana modeli DEĞİŞMEZ.
- Sıradaki deneyler: E8 öncelikli (root döndürmenin anlam kazandığı tek deney: 0,5 J, ölümler var), sonra E2, E4.

## 6. BEKLEMEDE

- Makale okuması tamamlandı (Parça 1–10); deney ve istatistik kararları §5.19'da.
- (Özgün katkı kararı verildi: §5.20.)

## 7. Çalışma biçimi

- Her modül sonrası küçük bir test (tests/) ve kısa açıklama.
- Commit mesajları anlamlı; tek dilde tutarlı.
- Sonuçlar CSV -> results/tables/, grafikler PNG -> results/figures/.
- Tüm parametreler configs/default.yaml'dan; koda sabit gömme.
- Önerilen geliştirme sırası: ağ+bölümleme -> radyo/enerji -> trafik -> router -> metrik+simülasyon
  -> B1-plain/B1/B2 -> fuzzy+B3 -> oracle+eğitim -> rank+controller (NF-MTAR) -> E1 -> E3/E5/E2/E8/E4 -> katkı.
