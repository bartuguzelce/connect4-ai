# CLAUDE.md — Connect Four AI Projesi (Yapay Zekâ Dönem Projesi)

> Bu dosya projenin **tek doğruluk kaynağıdır**. Claude Code her oturumda bunu okur.
> Projeyle ilgili her karar, kural ve tarih burada. Bir karar değişirse **önce bu dosyayı güncelle**,
> sonra koda geç. Dosyanın en altındaki "İlerleme Günlüğü"ne her oturum sonunda 1–3 satır ekle.

---

## 0. Claude için çalışma kuralları (önce bunu oku)

| Kural | Ayrıntı |
|---|---|
| **Konuşma dili** | Kullanıcılarla **Türkçe** konuş. Teknik terimlerin İngilizcesini parantez içinde ver (sunum ve final İngilizce). |
| **Kod / yorum / rapor / slayt dili** | **İngilizce** (değişken adları, docstring'ler, commit mesajları, rapor, sunum). |
| **Kim konuşuyor?** | Repo 3 kişinin. Oturumun başında kim olduğunu bilmiyorsan sor: Bartu, Ataberk veya Deniz. Görevleri §4'te. |
| **Anlatım tarzı** | Adım adım, yapılandırılmış, tablo ve karar ağaçlarıyla. Kullanıcı Sokratik / etkileşimli öğrenmeyi seviyor: önemli bir kavramdan önce kısa bir soru sorup düşündürmek iyidir, ama işi bekletme. |
| **Dosya çıktısı** | Bir dosyayı değiştirirken parça değil **tam ve çalışır** hâlini ver (kullanıcı tercihi). |
| **Anlaşılırlık zorunlu** | Hoca: *"Students are expected to understand, verify, and be able to explain all analyses, code, visualizations, and conclusions."* Her önemli kod parçasını yazdıktan sonra **ne yaptığını ve neden öyle yaptığını** 3–5 maddeyle açıkla. Kullanıcı Q&A'de bunu anlatabilmeli. |
| **Katma değer** | Hoca LLM kullanımına izin veriyor ama notu *"originality, analytical depth, critical evaluation, and added value beyond generic or directly copied AI-generated outputs"* belirliyor. Hazır cevap vermek yerine ekibin **kendi yorumunu** çıkarmasına yardım et: "Bu grafikten ne sonuç çıkarıyorsunuz?" diye sor, sonra eksikleri tamamla. |
| **Doğrulama** | Kod yazınca çalıştır, `pytest` geçmeli. Sayısal sonuçları uydurma; her sayı `results/` altındaki bir CSV'den gelmeli. |
| **Kapsam disiplini** | 23 Aralık sabit. Yeni fikir gelirse önce §10 takvimine sığıyor mu kontrol et. **18 Aralık'tan sonra yeni özellik yok, sadece düzeltme.** |
| **Arayüzler kutsal** | §6'daki fonksiyon imzalarını ekip onayı olmadan değiştirme; 3 kişi paralel çalışıyor. Değişirse bu dosyayı güncelle ve kullanıcıya "ekibe haber ver" de. |

---

## 1. Ders ve hoca bilgileri

- **Ders:** Artificial Intelligence — Fenerbahçe University, Department of Computer Engineering, 2026–2027 Fall
- **Hoca:** Dr. Adil Gürsel Karaçor
- **Not dağılımı:** Homework %5 · Midterm %25 · Final %35 · **Term Project (Report + Code + Presentation) %30** · Participation %5
- **İşlenen konular (slaytlar):**
  - W1 AI temelleri, ajanlar, mühendislik zinciri (Problem → Representation → Reasoning/Learning → Decision → Action → Evaluation), Python ortamı ve **reproducibility**
  - W2 Durum uzayı arama (BFS, DFS, UCS, A*, heuristics)
  - W3 Adversarial search (minimax, alpha-beta, move ordering) ve CSP
  - W4 Fuzzy logic (membership functions, Mamdani, Sugeno, defuzzification)
  - W5 Probabilistic reasoning (Bayes, Naive Bayes, Bayesian networks, HMM, base rate)
  - W6 ML foundations (k-NN, linear/logistic regression, k-means, RL girişi, scikit-learn, feature scaling)
  - W7 Validation & evaluation (holdout, k-fold, CV variants, nested CV, overfitting, bias–variance, learning/validation curves, **data leakage**, confusion matrix, precision/recall/F1, class imbalance, ROC-AUC, baselines, error analysis, **prediction-time availability**)
  - W9 Decision trees & ensembles (Gini, regularization, bagging, Random Forest, AdaBoost, Gradient Boosting, feature importance)
  - W10 Neural networks (perceptron, MLP, activations, cross-entropy, backprop, SGD/Adam, dropout, early stopping, **inference/deployment cost**)

---

## 2. Teslim kuralları (proje duyurusundan, birebir)

| Konu | Kural |
|---|---|
| **Sunum tarihi** | **23 Aralık 2026 (Çarşamba) — SEÇİLDİ.** İlk hafta sunanlar **120 üzerinden** değerlendirilir (+20 bonus). (30 Aralık = 100 üzerinden.) |
| **Rapor teslimi** | Sunumla **aynı gün** (23 Aralık). |
| **Süre** | Toplam 8 dk: **6 dk sunum + 2 dk Q&A**. Süreyi aşma. Prova şart. |
| **Konuşma** | **Tüm üyeler aktif, yaklaşık eşit süre** → 3 kişi × ~2 dk. |
| **Dil** | Sunum **İngilizce**. |
| **Format** | Serbest (PowerPoint, PDF, Canva, canlı demo…). Kendi laptop (HDMI) ya da önceden hocaya e-posta. |
| **Sunum içeriği** | (1) problem & objectives, (2) AI methods, algorithms, tools, (3) how you implemented, (4) results & key findings, (5) conclusions. **Görsel, diyagram, grafik, tablo, ekran görüntüsü, kısa madde; uzun paragraf yok.** |
| **Rapor** | Teknik rapor; şablon serbest ama akademik standart. **Önerilen 5–8 sayfa, maksimum 10.** Problem, metodoloji, uygulama, sonuçlar, çıkarımlar; şekil, tablo, kaynakça. |
| **Kod** | **Kodlama bileşeni zorunlu.** Kodun ne yaptığı ve çözüme katkısı **raporun ana metninde** açıklanmalı. Kaynak kod **ekte**; 5 sayfadan uzunsa sadece en önemli kısımlar. *"Simply including the code in the appendix without explaining its functionality in the main report is not sufficient."* |
| **Final hazırlık** | 30 Aralık'ta hoca final hazırlık sunumu yapacak, slaytlar Blackboard'a yüklenmeyecek → **o derse de gidin.** |

---

## 3. Proje tanımı

- **Başlık (Ödev 2'de teslim edildi, değiştirme):**
  *Connect X (Goal 4): A Game-Playing Agent with Evaluation Functions Built from Search, Fuzzy Logic and Machine Learning*
- **Oyun:** Connect Four — 6 satır × 7 sütun, art arda 4 taş dizen kazanır. Kaggle ConnectX ortamı (`rows=6, columns=7, inarow=4`).
- **Ana fikir:** Alpha-beta arama motoru sabit; değerlendirme fonksiyonu (evaluation function) değişken. Değerlendirme fonksiyonları üç aileden gelir ve karşılaştırılır:
  1. **El yapımı heuristik** (baseline) — pencere puanlama
  2. **Bulanık mantık** (W4) — Mamdani ve Sugeno
  3. **Veriden öğrenilmiş** (W5, W6, W9, W10) — Naive Bayes, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, MLP
- **Araştırma soruları (rapor ve sunumda kullan):**
  - RQ1: Alpha-beta ve hamle sıralaması aramayı ne kadar hızlandırıyor?
  - RQ2: Pozisyon değerlendirmede hangi model en iyi genelleniyor ve büyük veri (1M) gerçekten işe yarıyor mu?
  - RQ3: En doğru model, oyunda en güçlü ajan mı? (doğruluk ↔ hız ↔ kazanma oranı dengesi)
  - RQ4: Yorumlanabilir bulanık kurallar, öğrenilmiş modellerle yarışabiliyor mu?
- **Not:** Ödev 2 belgesindeki "research question" kısmı hocaya verilen belgeden çıkarıldı; ama raporda ve sunumda yukarıdaki RQ'ları kullanmak analitik derinlik için önemli.

### Veri kaynakları

| Kaynak | Link | İçerik | Kullanım |
|---|---|---|---|
| Kaggle ConnectX yarışması | https://www.kaggle.com/competitions/connect-x | `kaggle-environments` ortamı; hazır `random` ve `negamax` ajanları | Rakip ajanlar, kural doğrulama, (opsiyonel) Kaggle submission |
| Connect-4 Game Dataset (UCI) | https://www.kaggle.com/datasets/tbrewer/connect-4 · kaynak: https://archive.ics.uci.edu/dataset/26/connect+4 | 67.557 pozisyon, 8 hamle sonrası, sınıf: win/loss/draw (ilk oyuncu "x" açısından) | Temiz, küçük eğitim seti; hızlı deneyler |
| 1 Million Scored Connect 4 Positions | https://www.kaggle.com/datasets/judbut/1-million-scored-connect-4-positions | 1.000.000 skorlu pozisyon | Büyük ölçekli eğitim, öğrenme eğrisi |

> ⚠️ **AÇIK SORU — ilk iş:** 1M setinin sütunları ve **skorun anlamı henüz doğrulanmadı** (solver skoru mu? hangi oyuncunun açısından? kaç hamlede kazanç?). Bartu veriyi indirince ilk 5 satırı ve sütun açıklamasını buraya (§12) yaz. Model hedefi (sınıflandırma mı regresyon mu) buna göre kesinleşir.
> ⚠️ UCI formatı: 42 öznitelik `a1…g6` (sütun harfi + satır numarası, satır 1 muhtemelen **alt** satır), değerler `x / o / b`. **Yükleyiciyi yazarken birkaç pozisyonu elle çizip doğrula.**

---

## 4. Ekip ve görev dağılımı

| | 👤 **Bartu Güzelce** (240304500) | 👤 **Ataberk Alkan** (230304045) | 👤 **Deniz Mercan** (240304012) |
|---|---|---|---|
| **Modül** | **Veri & Makine Öğrenmesi** | **Oyun motoru & arama & entegrasyon** | **Heuristik & bulanık mantık & turnuva & analiz** |
| **Haftalar** | W5, W6, W7, W9, W10 | W2, W3 | W4, W7 |
| **Dosyalar** | `data.py`, `features.py`, `eval/learned.py`, `exp2`, `exp3`, `exp4` | `board.py`, `search.py`, `agents.py`, `exp1`, `submission/` | `eval/heuristic.py`, `eval/fuzzy.py`, `tournament.py`, `plotting.py`, `exp5`, `exp6` |
| **Grafikleri** | F2 model tablosu, F3 öğrenme eğrisi, F4 sızıntı, F-CM karışıklık matrisi | F1 arama verimi | F5 turnuva, F6 hız–güç |
| **Rapor bölümü** | Data, Method: Learned Eval, Results: Models | Introduction, Method: Search, Implementation | Method: Heuristic & Fuzzy, Results: Tournament, Discussion |
| **Ek sorumluluk** | README + reproducibility + kod eki | **Slayt birleştirme** | **Rapor birleştirme (editör)** |
| **Sunum (~2 dk)** | Data → models → validation | Problem → objectives → search engine | Tournament → findings → conclusion |

> Not: Ataberk / Deniz modül ataması Bartu ML'yi aldıktan sonra varsayılan olarak yapıldı. Ekip değiştirirse bu tabloyu güncelle.
> Bartu'nun yükü en ağır. Ataberk'in motoru ~14 Aralık'ta biterse MLP veya öğrenme eğrisi deneyini Ataberk devralabilir.

---

## 5. Teknoloji ve repo düzeni

- **Ortam:** VS Code + GitHub. Python **3.11** (kaggle-environments uyumluluğunu kontrol et; sorun çıkarsa 3.10). `python -m venv .venv`.
- **Kütüphaneler (`requirements.txt`, sürümleri sabitle):** `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `joblib`, `kaggle-environments`, `pytest`, `tqdm`. (Fuzzy için **kendi implementasyonumuz**; aşağıya bak. `scikit-fuzzy` sadece çapraz kontrol için opsiyonel.) MLP için `sklearn.neural_network.MLPClassifier` yeterli — PyTorch gerekmez.
- **Sabit seed:** `SEED = 42` (`src/c4/config.py`), her deneyde kullan.

```
connect4-ai/
├── CLAUDE.md                 # bu dosya
├── README.md                 # kurulum + "tüm deneyleri yeniden üret" komutları
├── requirements.txt
├── .gitignore                # .venv/, data/raw/, data/processed/, models/*.joblib, __pycache__/
├── data/
│   ├── raw/                  # Kaggle'dan indirilenler (git'e girmez)
│   └── processed/            # parquet/npz (git'e girmez)
├── models/                   # eğitilmiş modeller *.joblib (git'e girmez; küçükse release'e)
├── src/c4/
│   ├── __init__.py
│   ├── config.py             # SEED, ROWS=6, COLS=7, INAROW=4, yollar, WIN_SCORE
│   ├── board.py              # [Ataberk] tahta temsili ve kurallar
│   ├── search.py             # [Ataberk] minimax, alpha-beta, ordering, iterative deepening
│   ├── agents.py             # [Ataberk] Kaggle uyumlu ajan üreticileri
│   ├── features.py           # [Bartu] board → feature vector (eğitim VE oyun aynı fonksiyonu kullanır)
│   ├── data.py               # [Bartu] UCI + 1M yükleyiciler, ayna grupları
│   ├── tournament.py         # [Deniz] maç/turnuva düzeneği, Wilson CI
│   ├── plotting.py           # [Deniz] ortak grafik stili
│   └── eval/
│       ├── __init__.py
│       ├── heuristic.py      # [Deniz]
│       ├── fuzzy.py          # [Deniz]
│       └── learned.py        # [Bartu]
├── experiments/              # her biri tek komutla çalışır, sonucu results/ altına yazar
│   ├── exp1_search_nodes.py
│   ├── exp2_train_models.py
│   ├── exp3_learning_curve.py
│   ├── exp4_leakage.py
│   ├── exp5_tournament.py
│   └── exp6_speed_vs_strength.py
├── results/
│   ├── *.csv                 # ham sonuçlar (git'e girer)
│   └── figures/*.png         # 300 dpi (git'e girer)
├── tests/                    # pytest
├── submission/main.py        # (opsiyonel) Kaggle'a tek dosya ajan
├── report/                   # rapor taslağı + şekiller
└── slides/
```

### Git kuralları
- `main` her zaman çalışır. Herkes kendi dalında: `bartu/ml-models`, `ataberk/search`, `deniz/fuzzy` gibi.
- Küçük commit, İngilizce mesaj (`feat: add alpha-beta with move ordering`). PR → bir kişi göz atar → merge.
- `pytest` geçmeden merge yok. Veri ve büyük model dosyası commit'lenmez.

---

## 6. Arayüz sözleşmesi (paralel çalışmanın anahtarı — değiştirme)

### 6.1 Tahta (`board.py`)
- Temsil: `np.ndarray`, `shape=(6, 7)`, `dtype=np.int8`. **Satır 0 = en üst** (Kaggle'ın düz listesiyle aynı: `index = r*7 + c`).
- Değerler: `0` boş, `1` oyuncu 1, `2` oyuncu 2. `mark ∈ {1, 2}` hamle sırası kimdeyse.
```python
def from_kaggle(obs_board: list[int]) -> np.ndarray          # 42 elemanlı liste → (6,7)
def legal_moves(board) -> list[int]                           # dolu olmayan sütunlar
def play(board, col: int, mark: int) -> np.ndarray            # YENİ tahta döndürür (kopya)
def is_win(board, mark: int) -> bool
def is_full(board) -> bool
def opponent(mark: int) -> int                                # 3 - mark
def mirror(board) -> np.ndarray                               # board[:, ::-1]
def canonical_key(board) -> bytes                             # min(board, mirror) → ayna grubu kimliği
def render(board) -> str                                      # terminalde görüntüleme
```

### 6.2 Değerlendirme fonksiyonu (herkesin uyacağı imza)
```python
EvalFn = Callable[[np.ndarray, int], float]
def eval_fn(board: np.ndarray, mark: int) -> float
```
- Sadece **terminal olmayan** yaprak düğümlerde çağrılır (kazanç/beraberlik kontrolünü `search.py` yapar).
- Dönüş **[-1, 1]**: pozitif = `mark` için iyi. Öğrenilmiş modellerde `P(win) - P(loss)`.
- `search.py` terminal skorları: kazanç `+WIN_SCORE - ply`, kayıp `-WIN_SCORE + ply`, beraberlik `0` (`WIN_SCORE = 1000`; hızlı kazancı tercih ettirir).

### 6.3 Arama (`search.py`)
```python
@dataclass
class SearchResult: col: int; score: float; nodes: int; depth: int; time_s: float

def minimax(board, mark, depth, eval_fn) -> SearchResult
def alphabeta(board, mark, depth, eval_fn, ordering: bool = True) -> SearchResult
def iterative_deepening(board, mark, eval_fn, time_limit_s: float, max_depth: int = 42) -> SearchResult
```
- Hamle sıralaması: merkezden dışa `[3, 2, 4, 1, 5, 0, 6]`; ID'de önceki iterasyonun en iyi hamlesi önce.
- `nodes` sayacı **zorunlu** (Deney 1).
- Opsiyonel: transposition table (`canonical_key` ile) — zaman kalırsa.

### 6.4 Ajanlar (`agents.py`)
```python
def make_agent(eval_fn, depth: int | None = None, time_limit_s: float | None = None) -> Callable[[obs, config], int]
def random_agent(obs, config) -> int
```
- Kaggle imzası: `agent(obs, config) -> int`. `obs.board` (42 liste), `obs.mark`. Süre limitini sabit yazma; `config.actTimeout`'u oku ve güvenlik payı bırak.

### 6.5 Özellikler (`features.py`) — W7 "prediction-time availability"
```python
def board_features(board: np.ndarray, mark: int) -> np.ndarray   # float32, sabit uzunluk
FEATURE_NAMES: list[str]
```
- **Perspektif normalizasyonu:** hücreler `+1` = sıradaki oyuncu (`mark`), `-1` = rakip, `0` = boş → 42 özellik.
- Mühendislik özellikleri (her iki taraf için): açık 2'li ve 3'lü pencere sayısı, merkez sütun taş farkı, taş sayısı (ply), anında kazandıran hamle sayısı.
- **Aynı fonksiyon hem eğitimde hem oyunda kullanılır.** Oyunda olmayan bilgi (ör. oyunun sonucu, gelecek hamleler) özellik olamaz → sızıntı.

### 6.6 Öğrenilmiş değerlendirme (`eval/learned.py`)
```python
class LearnedEval:
    def __init__(self, model_path: str): ...      # joblib: {"model", "feature_names", "classes"}
    def __call__(self, board, mark) -> float: ... # P(win) - P(loss)
```

---

## 7. Modül tasarım notları

### 7.1 Heuristik (Deniz) — baseline
- 69 adet 4'lü pencere (yatay 24, dikey 21, çapraz 12+12). Pencere puanı örneği: kendi 3 + 1 boş = +5, kendi 2 + 2 boş = +2, rakip 3 + 1 boş = −4; merkez sütundaki her kendi taşı +3. Sonucu `tanh(score / K)` ile [-1, 1]'e sıkıştır.
- **Vektörize et** (numpy): alpha-beta saniyede binlerce kez çağırır.

### 7.2 Bulanık değerlendirme (Deniz) — W4, kesilmeyecek
- **Kendi implementasyonumuz** (hız + anlaşılabilirlik; `skfuzzy.ControlSystem` alpha-beta içinde çok yavaş).
- Girdiler (örnek): `my_threats` (kendi açık 3'lüleri), `opp_threats`, `center_control` (merkez taş farkı), `mobility`/ply.
- Üyelik fonksiyonları: üçgen/yamuk, `low / medium / high`.
- 8–12 kural, ör. *IF my_threats is high AND opp_threats is low THEN advantage is strong*.
- **İki versiyon:** Mamdani (centroid defuzzification) ve Sugeno (ağırlıklı ortalama) → hız ve güç karşılaştırması rapora girer.
- Rapor için: üyelik fonksiyonu grafiği + kural tablosu + bir pozisyon üzerinde adım adım hesap örneği (hoca "worked example" seviyor).

### 7.3 Öğrenilmiş modeller (Bartu) — W5–W10
| Model | sklearn | Not |
|---|---|---|
| Baseline | `DummyClassifier(strategy="most_frequent")` | **Zorunlu** (W7.21) |
| Naive Bayes | `GaussianNB` (veya ham hücrelerde `CategoricalNB`) | W5; bağımsızlık varsayımı tartışılacak |
| Logistic Regression | `LogisticRegression(max_iter=…)` + `StandardScaler` | W6; en hızlı öğrenilmiş eval adayı |
| Decision Tree | `DecisionTreeClassifier(max_depth=…)` | W9; yorumlanabilir, feature importance |
| Random Forest | `RandomForestClassifier` | W9; muhtemelen en doğru ama oyunda yavaş |
| Gradient Boosting | `HistGradientBoostingClassifier` | W9; 1M'de hızlı eğitim |
| MLP | `MLPClassifier` + `StandardScaler`, early stopping | W10 |
- Hiperparametre: küçük grid, **sadece eğitim+doğrulama** üzerinde; test seti en sona kadar dokunulmaz (W7.10–7.11).
- Her model için kaydet: doğruluk, macro-F1, ROC-AUC (OvR), eğitim süresi, **pozisyon başına tahmin süresi (µs)**.
- Sınıf dengesizliğini raporla (win/loss/draw oranları; W7.18).

---

## 8. Deneyler (her biri `experiments/` altında tek komut, çıktı `results/`)

| # | Sahip | Soru | Protokol | Çıktı |
|---|---|---|---|---|
| **E1** | Ataberk | RQ1: Arama verimi | Rastgele oynanmış 6–12 ply'lik 50 terminal olmayan pozisyon; derinlik 1–7 (minimax ~5'te durabilir); minimax / α-β / α-β+ordering; düğüm sayısı ve süre | `e1_nodes.csv`, **F1** (log ölçek çizgi grafik) |
| **E2** | Bartu | RQ2: Model karşılaştırma | Ayna-gruplu `GroupKFold(5)` (gruplar `canonical_key`); 7 model; metrikler §7.3; en iyi model için karışıklık matrisi + hata analizi (hangi pozisyonlarda yanılıyor?) | `e2_models.csv`, **F2** tablo, **F-CM** |
| **E3** | Bartu | RQ2: Büyük veri işe yarıyor mu? | Eğitim boyutu 1k, 10k, 100k, (tümü) × 2–3 model; train ve validation skorları | `e3_learning_curve.csv`, **F3** |
| **E4** | Bartu | Sızıntı (W7.15) | Aynı model: (a) **ayna augmentasyonu ayrımdan ÖNCE** + rastgele KFold (yanlış) vs (b) ayrımdan SONRA + GroupKFold (doğru). Fark = sızıntının şişirdiği skor | `e4_leakage.csv`, **F4** çubuk grafik |
| **E5** | Deniz | RQ3–4: Turnuva | Ajanlar: random, Kaggle negamax, AB+heuristic, AB+fuzzy(Mamdani), AB+fuzzy(Sugeno), AB+NB, AB+LR, AB+en iyi ağaç modeli, AB+MLP. **Eşit derinlik (ör. 4)** ve **eşit süre (ör. 1 s/hamle)** iki ayrı koşu. Çift başına 100 oyun (50 beyaz / 50 siyah). **İlk 2 hamle rastgele** (deterministik ajanlar aynı oyunu tekrarlamasın). Kazanma oranı + **Wilson %95 güven aralığı** | `e5_tournament.csv`, **F5** |
| **E6** | Deniz | RQ3: Hız ↔ güç | E2'deki tahmin süresi + E5'teki ms/hamle ve ulaşılan derinlik vs. heuristik'e karşı kazanma oranı (scatter, Pareto) | `e6_speed_strength.csv`, **F6** |

> **Beklenen en güçlü bulgu (doğrulanmadan iddia etme!):** En doğru model (RF/GB) oyunda yavaş olduğu için eşit süre koşusunda daha sığ arar; hızlı ama biraz daha az doğru model (LR) veya heuristik kazanabilir → "doğruluk ≠ oyun gücü" (W10 deployment cost). Sonuç farklı çıkarsa **o da bulgudur**; dürüstçe raporla.

---

## 9. Rapor ve sunum planı

### 9.1 Rapor (İngilizce, 5–8 sayfa, max 10) — editör: Deniz
1. **Abstract** (5–6 cümle, en sonda yazılır)
2. **Introduction** — problem, objectives, RQ1–RQ4 *(Ataberk)*
3. **Background** — minimax/α-β, fuzzy inference, learned evaluation functions; Connect Four'un çözülmüş bir oyun olması (Allis, 1988) *(Ataberk)*
4. **Data** — 3 kaynak, format, sınıf dağılımı, ön işleme, ayna grupları *(Bartu)*
5. **Methodology** — 5.1 Search *(Ataberk)*; 5.2 Heuristic & Fuzzy *(Deniz)*; 5.3 Learned evaluation *(Bartu)*; 5.4 Evaluation protocol *(Bartu + Deniz)*
6. **Implementation** — mimari diyagramı (modüller + arayüzler), **kodun ne yaptığı ve katkısı** (zorunlu!), kısa kod alıntıları *(Ataberk)*
7. **Results** — E1–E6, her şeklin altında 2–3 cümle yorum *(herkes kendi deneyini)*
8. **Discussion** — eleştirel değerlendirme, sınırlamalar (veri setinin yalnız 8-ply olması, sabit derinlik, Python hızı…), neyi farklı yapardık *(Deniz)*
9. **Conclusion** *(Deniz)*
10. **References** — Russell & Norvig (AIMA), Allis (1988), scikit-learn, Kaggle ConnectX, UCI dataset, ders slaytları
- **Appendix A:** en önemli kod parçaları (≤5 sayfa): `alphabeta`, `board_features`, fuzzy çıkarım, turnuva döngüsü *(Bartu derler)*
- **Appendix B:** reproducibility — repo linki, kurulum, deney komutları, seed

### 9.2 Sunum (İngilizce, 6 dk + 2 dk Q&A) — birleştiren: Ataberk
| # | Slayt | Konuşan | Süre |
|---|---|---|---|
| 1 | Title + team | Ataberk | 0:10 |
| 2 | Problem & objectives (RQ'lar) | Ataberk | 0:40 |
| 3 | System architecture (diyagram) | Ataberk | 0:30 |
| 4 | Search engine + **F1** | Ataberk | 0:40 |
| 5 | Data + features (+ ayna simetrisi görseli) | Bartu | 0:40 |
| 6 | Models + **F2** (+ F-CM küçük) | Bartu | 0:45 |
| 7 | Validation: **F3** + **F4** (sızıntı) | Bartu | 0:35 |
| 8 | Fuzzy evaluation (üyelik fonk. + 2 kural) | Deniz | 0:35 |
| 9 | Tournament **F5** + **F6** | Deniz | 0:55 |
| 10 | Key findings & conclusion (3 madde) | Deniz | 0:30 |
- Opsiyonel: 10–15 sn'lik **kayıtlı** oyun GIF'i (canlı demo riskli). Slayt PDF'ini 22 Aralık'ta hocaya e-postayla yedek gönder.

### 9.3 Muhtemel Q&A soruları (herkes hepsine cevap verebilmeli)
- Neden alpha-beta minimax ile aynı hamleyi bulur ama daha az düğüm açar?
- Hamle sıralaması neden merkezden başlıyor?
- Ayna simetrisi neden sızıntıya yol açar; nasıl önlediniz?
- Neden sadece doğruluk değil F1/AUC? Baseline'ınız neydi?
- Random Forest daha doğruysa neden oyunda kaybetti / kazandı?
- Mamdani ile Sugeno farkı ne? Neden kendi fuzzy implementasyonunuz?
- 1M veri gerçekten fark yarattı mı? (öğrenme eğrisini göster)
- Connect Four çözülmüş bir oyun; projenizin değeri ne? (cevap: amaç mükemmel oyuncu değil, değerlendirme fonksiyonu yaklaşımlarını kontrollü karşılaştırmak)

---

## 10. Takvim (bugün 7 Aralık Pzt → hedef 23 Aralık Çar)

| Tarih | Bartu (ML) | Ataberk (Motor) | Deniz (Fuzzy/Turnuva) | Ortak |
|---|---|---|---|---|
| **7–8 Ara** | Veri indir, 1M sütunlarını çöz → §12; `data.py` | Repo, `requirements.txt`, `config.py`; `board.py` + testler | `heuristic.py` (vektörize) | Repo kurulumu, bu dosya, arayüz onayı |
| **9–11 Ara** | `features.py` + testler; UCI'de ilk modeller | `search.py`: minimax, α-β, ordering, düğüm sayacı | `fuzzy.py` Mamdani; üyelik grafikleri | — |
| **12–14 Ara** | E2 tam (7 model, GroupKFold), E4 sızıntı | Iterative deepening, `agents.py`, **E1** | Sugeno; `tournament.py` (heuristik ajanlarla test) | 14 Ara: ara kontrol toplantısı |
| **15–17 Ara** | E3 öğrenme eğrisi; `learned.py` + modelleri kaydet | Entegrasyon: tüm eval'lar motorda; hız optimizasyonu; (ops.) Kaggle submission | **E5** turnuva koşuları, **E6** | 17 Ara: tüm sonuç CSV'leri hazır |
| **18 Ara** | Şekiller son hâli | Şekiller son hâli | `plotting.py` ile tüm şekiller ortak stil | 🔒 **Feature freeze** |
| **19–20 Ara** | Rapor bölümleri + Appendix A/B | Rapor bölümleri + slaytları birleştir | Rapor bölümleri + raporu birleştir | Her şeklin yorumunu **ekip birlikte** yazar |
| **21 Ara** | Gözden geçirme | Gözden geçirme | Gözden geçirme | Tam taslak okuma; README'deki komutlarla deneyleri temiz kurulumda yeniden çalıştır |
| **22 Ara** | — | — | — | **2 tam prova (kronometre)**, Q&A tatbikatı (§9.3), slaytı hocaya e-posta, rapor PDF |
| **23 Ara** | 🎯 | 🎯 | 🎯 | **Sunum + rapor teslimi** |

---

## 11. Kalite kontrol listesi (teslimden önce hepsi ✅ olmalı)

- [ ] `pip install -r requirements.txt` + README komutlarıyla tüm deneyler temiz ortamda yeniden üretiliyor
- [ ] Her şekil bir CSV'den çiziliyor; raporda geçen her sayı bir CSV'de var
- [ ] Baseline var (Dummy + heuristik); metrikler sadece doğruluk değil
- [ ] Test seti hiperparametre seçiminde kullanılmadı; ayna-gruplu ayrım uygulandı
- [ ] Turnuvada renk değişimi, rastgele açılış, güven aralıkları var
- [ ] Rapor 5–8 sayfa; kod ana metinde açıklanmış; ek ≤5 sayfa; kaynakça var
- [ ] Her şeklin altında yorum (ne görüyoruz + neden + ne anlama geliyor)
- [ ] Discussion'da sınırlamalar dürüstçe yazılmış
- [ ] Slaytlar görsel ağırlıklı, uzun paragraf yok; 3 kişi × ~2 dk; prova ≤ 6:00
- [ ] Herkes §9.3 sorularını cevaplayabiliyor; herkes diğer iki modülü 1 dakikada anlatabiliyor

---

## 12. Açık sorular / kararlar kaydı

| Tarih | Konu | Durum |
|---|---|---|
| 7 Ara | 1M setinin sütunları ve skor anlamı | ❓ Bartu indirip buraya yazacak (ilk 5 satır + açıklama) |
| 7 Ara | Ataberk = motor, Deniz = fuzzy/turnuva ataması | ⚠️ Varsayılan; ekip onaylasın |
| 7 Ara | Kaggle'a submission | Opsiyonel; sadece zaman kalırsa (LR veya heuristik ajanla, tek dosya) |
| 7 Ara | Sunum tarihi 23 Aralık | ✅ Kesin |
| 7 Ara | Fuzzy modülü | ✅ Kalıyor, kesilmeyecek |
| 7 Ara | Ortam: VS Code + GitHub | ✅ Kesin |

---

## 13. Geçmiş (bu projeye nasıl gelindi — bağlam)

- Hoca "Kaggle'dan verisi fazla bir proje" istedi. Önerilen fikirler: Azure predictive maintenance, satranç, Spotify, Sudoku, Steam, film önerisi.
- Ekip önce Spotify'ı seçti, sonra **Connect X (hedef 4)** oyununa geçti.
- Kullanıcının endişesi: oyun projeleri "algoritmaya kayıyor" (veri ikincil kalıyor). Çözüm: veri, **değerlendirme fonksiyonunu öğrenmek** için merkezde; Kaggle verisiyle modeller eğitilip doğrulanıyor ve oyunda test ediliyor.
- **Ödev 1:** grup kuruldu. **Ödev 2:** konu bildirimi teslim edildi (İngilizce, tek sayfa, FBÜ logolu; başlık "HOMEWORK ASSIGNMENT 2 / Project Topic"; bölümler: Project Topic, Datasets and Environment; grup üyeleri altta).
- Vize Hafta 1–6'yı kapsadı. Final 35%; 30 Aralık'taki final hazırlık dersi kaçırılmamalı.

---

## 14. İlerleme Günlüğü (her oturum sonunda ekle: tarih — kim — ne yapıldı — sıradaki adım)

- 2026-12-07 — Bartu — Plan ve CLAUDE.md oluşturuldu. Sıradaki: repo kurulumu, arayüz onayı, veri indirme.
- 2026-12-07 — Bartu — Repo iskeleti kuruldu (Ataberk'in §10 işi; ona haber verildi mi kontrol et): `git init`, `requirements.txt` (sürümler sabit, Py 3.11, + `kaggle` CLI), `.gitignore`, `pyproject.toml` (`pip install -e .`, pytest `pythonpath=src`), `config.py`, README, `tests/test_config.py` (3 test geçiyor). ConnectX ortamı random vs negamax ile doğrulandı. Henüz commit yok. Sıradaki: Kaggle token → veri indir → 1M formatını §12'ye yaz.
