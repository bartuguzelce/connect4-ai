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
| Connect-4 Game Dataset (UCI) | https://www.kaggle.com/datasets/tbrewer/connect-4 · kaynak: https://archive.ics.uci.edu/dataset/26/connect+4 | 67.557 pozisyon, 8 hamle sonrası, sınıf: win/loss/draw (ilk oyuncu "x" açısından) | **Kullanılmıyor (8 Ara kararı, §12).** Kaggle'daki `tbrewer` kopyası UCI değil; asıl UCI indirilmedi |
| 1 Million Scored Connect 4 Positions (artık "10M Connect 4 positions & evaluations") | https://www.kaggle.com/datasets/judbut/1-million-scored-connect-4-positions | `C4_dataset_evaluated.csv`: 10.000.000 skorlu pozisyon (**ana eğitim verisi**, §12.1); `connect4_dataset_scored.csv`: 1M, gürültülü | Büyük ölçekli eğitim, öğrenme eğrisi |

> ✅ **Çözüldü (7 Ara):** 1M setinin sütunları ve skorun anlamı → **§12.1**. Kısaca: Kaggle sırası (`pos_01` sol üst), `+1` ilk oyuncu, skor [−1, 1] ve **ilk oyuncunun açısından**. Dikkat: `tbrewer/connect-4` UCI değil; 1M seti artık 10M'lik ikinci bir dosya da içeriyor.
> ℹ️ UCI seti kullanılmıyor (8 Ara, §12). Format notu yalnız ileride gerekirse diye: 42 öznitelik `a1…g6`, değerler `x / o / b`.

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
- ✅ **eval_fn çağrı kuralı (17 Ara, Ataberk): (a) minimax stili.** Yapraklarda `eval_fn(board, root_mark)` çağrılır: `mark` **her zaman kökteki (hamle arayan) oyuncu**, yapraktaki sıra kimde olursa olsun. Skorlar hep kök oyuncunun açısından; MAX düğümü = sıra kök oyuncuda, MIN düğümü = sıra rakipte. İşaret çevirme (negamax) yok, bu yüzden eval'ın sıfır toplamlı olması (`f(b, 1) = −f(b, 2)`) **gerekmez** (Deniz'in heuristiği değil). Terminal skorlarda `ply` = kökten itibaren oynanan hamle sayısı. `LearnedEval` bu kurala zaten uyuyor (sıradaki oyuncu ≠ `mark` ise işareti çeviriyor).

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
- 16 Ara (Bartu): isteğe bağlı ek parametreler `single_thread=True`, `mirror_average=True` (imza geriye uyumlu). Varsayılan olarak tahta ve aynası tek çağrıda değerlendirilip ortalaması döner (simetrik değerlendirme); ham model için `mirror_average=False`. **Ekibe haber ver.**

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
- Her model için kaydet: doğruluk, macro-F1, ROC-AUC, eğitim süresi, **pozisyon başına tahmin süresi (µs)**.
- **Hedef ikili (§12, 7 Ara kararı):** win = sıradaki oyuncunun skoru > 0. ROC-AUC ikili, OvR gerekmez.
- Sınıf dengesizliğini raporla (win/loss oranları; W7.18).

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
| 7 Ara | 1M setinin sütunları ve skor anlamı | ✅ Çözüldü — aşağıdaki **§12.1**'e bak |
| 7 Ara | **Hedef değişken** | ✅ **2 sınıf (Seçenek B):** sıradaki oyuncunun açısından skor > 0 → `win` (1), değilse `loss` (0). Gerekçe: W5/W6/W7 slaytlarındaki ikili tanımlarla birebir (2×2 karışıklık matrisi, tek ROC eğrisi, sigmoid LR); τ gibi keyfi bir eşik yok. Taban oran: %72,4 win (9M bitmemiş pozisyon). Değişmeyen: `LearnedEval` yine `P(win) − P(loss)` = `2·P(win) − 1` döndürür, `classes = [0, 1]`. 3 sınıf + τ (A) ve regresyon (C) yalnızca zaman kalırsa ek analiz. |
| 7 Ara | E2 varsayılanları | ✅ Örnek **1M** (ilk deneme 200k idi; ızgara genişletilip 1M'e çıkıldı, ~12 dk, en fazla 3,2 GB RAM), ayna gruplu %20 test (`GroupShuffleSplit`, SEED=42), `GroupKFold(5, shuffle)`, model seçimi CV ROC-AUC ile, NB = `GaussianNB` (50 özellik). Tahmin süresi hem toplu hem **tek pozisyon** ölçülür. |
| 7 Ara | `tbrewer/connect-4` UCI seti **değil** (oyun sonu tahtaları) → asıl UCI setini ayrıca indir mi? | ✅ **Hayır (8 Ara, Bartu).** Gerekçe: 10M `evaluated` set eğitim ve test için yeterli; takvimde yer yok. Raporun Data bölümünde tek cümleyle belirtilir ("Kaggle'daki tbrewer kopyası UCI'nin 8-ply seti değil, oyun sonu kayıtları"). Zaman kalırsa ⚪ dış doğrulama seti olarak eklenebilir. |
| 7 Ara | "1M" yerine hangi dosya: `connect4_dataset_scored.csv` (1M, gürültülü) mı, `C4_dataset_evaluated.csv` (10M, temiz) mı? | ✅ **`C4_dataset_evaluated.csv` (10M)** ana eğitim verisi. Gerekçe: etiketler tutarlı (tek hamlede kazanılan pozisyonlarda işaret %100 doğru), tekrar yok, E3 öğrenme eğrisi 1k→10M'e uzayabilir. `scored` (1M) sadece opsiyonel "etiket kalitesi vs miktar" karşılaştırması için tutulur (zaman kalırsa). Raporda "neden 1M değil 10M" sorusuna bu gerekçe verilir. |
| 7 Ara | Ataberk = motor, Deniz = fuzzy/turnuva ataması | ✅ İkisi de onayladı (7 Ara); değişiklik olursa Bartu bildirecek |
| 8 Ara | **E5'e girecek öğrenilmiş modeller** | ✅ **NB, LR, HGB, MLP** (final sürümler, 8,8M pozisyonla eğitilmiş, `models/final_<ad>.joblib`). "En iyi ağaç modeli" = **HistGradientBoosting**: E2'de ağaç modelleri içinde en yüksek test AUC (0,9766 vs RF 0,9686); RF tek çağrıda daha yavaş ve dosyası ~300 MB. NB'nin hiperparametresi E2'den (`var_smoothing=1e-3`), diğerleri E2/E3 ile aynı. Model dosyaları: ✅ GitHub Release **`models-v1`** (4 dosya, ~2,8 MB; indirme komutu README §3). Model yeniden eğitilirse yeni sürüm (`models-v2`) açılır, eskisi silinmez. **Güncelleme (8 Ara, Bartu): final MLP 512-256-128'e büyütüldü → `models-v2`.** Gerekçe: doğrulama eğrisi (`e2c_validation_curve.csv`) E2 seçiminin (256-128-64) ızgara kenarında kaldığını gösterdi (0,9818 → 0,9830). Bedeli ~3,5× işlem/pozisyon; eşit süre turnuvasında bunun etkisi E5/E6'da görülecek (RQ3). v1 MLP Release `models-v1`'de kalıyor → istenirse ikisi de turnuvaya girebilir. Ekibe haber ver. |
| 14 Ara | **PR #2 takım incelemesi (Deniz): iki sızıntı riski** | ✅ İkisi de kabul edildi ve düzeltildi. (1) Final test seti (`data.final_split`, 200k ayna grubu = 214.876 pozisyon) artık **her model seçiminden önce** ayrılıyor; E2 ve E2c yalnız kalan havuzdan örnekliyor (önceden E2'nin 1M örneği test pozisyonlarının ~1/9'unu içerebiliyordu). Test setinin kendisi değişmedi (aynı indeksler). (2) MLP'nin erken durdurma doğrulaması artık **ayna gruplu** (`c4.mlp.GroupedEarlyStoppingMLP`: gruplar 42 hücre özelliğinden hesaplanıyor, ölçekleyici yalnız eğitim kısmında öğreniliyor, en iyi epoch'un ağırlıkları saklanıyor). E2 MLP ızgarasına 512'li mimariler eklendi (ızgara kenarı). MLP kullanan tüm deneyler ve final modeller yeniden üretildi → `models-v3`. **Sonuç (15 Ara):** E2'de NB/DT/RF/HGB ayarları aynı kaldı, LR C=1→10, MLP 512-256-128-64 seçildi; test AUC'ler en fazla ~0,001 oynadı. Final MLP v3 test AUC **0,9940** (v2 0,9938, v1 0,9927), LR 0,9592 (aynı). Uygulamada bulunan bir hata da düzeltildi: `partial_fit` tamsayı seed'i her epoch yeniden kurduğu için mini-batch sırası her epoch aynıydı → iç ağa tek bir `RandomState` veriliyor (test var). |
| 16 Ara | **Model denetimi → ayna ortalaması ve aileler arası karşılaştırma** | ✅ Denetim: final MLP ayna tutarsız (test setinde işaret uyuşmazlığı %3,8; açılışta sütun 2 +0,87, sütun 4 +0,12). `LearnedEval` artık varsayılan olarak tahta + aynasının ortalamasını döndürüyor: MLP test AUC 0,9940 → **0,9946**, çağrı ~135 → ~172 µs, açılış simetrik (sütun 2/4 +0,50; merkez +1,00, Allis 1988 ile aynı sıra). Model dosyaları değişmedi (release yok). E2d (`exp2d_evaluator_comparison.py`): aynı test etiketleriyle AUC — heuristik 0,836 · Mamdani 0,814 · Sugeno 0,799 · NB 0,899 · LR 0,959 · HGB 0,980 · MLP 0,995; çağrı süresi heuristik ~8 µs, fuzzy ~40, MLP ~172, HGB ~630; fuzzy test pozisyonlarının %37,5'inde 0. |
| 16 Ara | **Tarayıcı demosu** (`demo/`) | ✅ Bartu istedi. `python demo/server.py` → http://127.0.0.1:8765: insan vs yapay zekâ, değerlendirici (7 seçenek) ve derinlik (1–7) seçilebilir, her sütun için arama skoru + statik değerlendirme çubuğu. Yalnız standart kütüphane, yalnız 127.0.0.1. Arama `demo/demo_search.py`'de **yalnız demo için** (negamax alpha-beta, merkezden sıralama, son seviyede toplu değerlendirme; 5 test): hiçbir deney kullanmıyor. **20 Ara:** `search.py`'ye geçirilmeyecek (feature freeze); demo ayrı kalıyor, README buna göre güncellendi. Sunumda canlı demo yerine kısa kayıt/GIF önerilir (§9.2). |
| 21 Ara | **E5 protokolünün son hâli** | ✅ Çift başına **98 oyun** (49 iki hamlelik açılışın hepsi × 2 renk; planda 100 rastgele oyun vardı), eşit derinlik **4** ve eşit süre **0,25 s/hamle** (planda 1 s; tek işlemde ~16 saat sürerdi), 4 paralel işlem, Wilson %95. Eşit süre koşusu 21 Ara'da boş makinede yenilendi (`55bdeda`). MLP iki modda da birinci (genel puan 90,8 / 90,8); HGB heuristiğe karşı %77,6 → %40,8; eşit sürede fuzzy ≈ LR. Ortadaki ajanların sırası makineye göre değişiyor → raporda sıralanmayacak. |
| 7 Ara | Kaggle'a submission | Opsiyonel; sadece zaman kalırsa (LR veya heuristik ajanla, tek dosya) |
| 7 Ara | Sunum tarihi 23 Aralık | ✅ Kesin |
| 7 Ara | Fuzzy modülü | ✅ Kalıyor, kesilmeyecek |
| 7 Ara | Ortam: VS Code + GitHub | ✅ Kesin |
| 7 Ara | GitHub reposu: `bartuguzelce/connect4-ai` (7 Ara'dan beri herkese açık) | ✅ Açıldı; Ataberk ve Deniz collaborator; PR #1 (veri bulguları, `data.py`, `features.py`) `main`'e merge edildi; ekip rehberi gönderildi |

### 12.1 Veri formatı — doğrulanmış bulgular (2026-12-07, Bartu; sayılar 8 Ara'da `results/e0_data_audit.csv` ile yeniden üretildi)

İndirme: `kaggle datasets download tbrewer/connect-4 -p data/raw/uci --unzip` ve
`kaggle datasets download judbut/1-million-scored-connect-4-positions -p data/raw/1m --unzip`.
Kaggle'daki 1M seti güncellenmiş: başlığı artık "10M Connect 4 positions & evaluations" (23 Kasım 2026) ve **iki dosya** içeriyor.

| Dosya | Satır | Sütunlar | Etiket (`winner`) |
|---|---|---|---|
| `data/raw/uci/c4_game_database.csv` (tbrewer) | 376.640 | `pos_01…pos_42`, `winner` | {−1, 0, +1}; tahtaların %96,5'i **zaten bitmiş** (4'lü var) → oyun sonu kayıtları, **UCI'nin 8-ply seti değil** |
| `data/raw/1m/connect4_dataset_scored.csv` | 999.999 | `pos_01…pos_42`, `winner`, `last_player` | [−1, 1] arası **2 ondalıklı skor** (179 farklı değer); %26,4 tekrar eden tahta |
| `data/raw/1m/C4_dataset_evaluated.csv` | 9.999.999 | + `is_terminal` | [−1, 1] arası **4 ondalıklı skor** (20.001 farklı değer); tüm dosyada birebir tekrar yok, %10 terminal |

Ortak format (elle değil, kodla doğrulandı; kanıt sayıları `e0_data_audit.csv`'de):
- **Hücre sırası = Kaggle ile aynı:** `pos_01` sol üst, satır satır (`index = r*7 + c`, satır 0 = en üst). Kanıt: bu yorumda yerçekimi ihlali üç dosyada da %0; "pos_01 = sol alt" yorumunda %96,1 (tbrewer) – %99,96 (evaluated).
- **Hücre değerleri:** `+1` = ilk oynayan, `−1` = ikinci, `0` = boş. `count(+1) − count(−1) ∈ {0, 1}` → +1 hep önce oynuyor (`scored` ve `evaluated`'da %100; **tbrewer'da yalnız %74,4** — o dosyada kural farklı, kullanmadığımız için araştırılmadı). Bizim §6.1 temsiline dönüşüm: `+1 → 1`, `−1 → 2`.
- **`last_player`** = son hamleyi yapan; tahtadan türetilebiliyor (sızıntı değil ama gereksiz). Sıradaki oyuncu = `−last_player`.
- **Skorun perspektifi: mutlak, + = ilk oyuncu (+1) iyi.** Kanıt: 4'lü olan tahtalarda etiket işareti gerçek kazananla `scored` ve `evaluated`'da %100 aynı (tbrewer %99,7); sıradaki oyuncunun tek hamlede kazanabildiği (terminal olmayan) pozisyonlarda etiketin işareti sıradaki oyuncunun mutlak işaretini izliyor. → `features.py`'de `mark`'a göre çevirmek gerekiyor: `y_mark = winner` (mark=1) veya `−winner` (mark=2).
- **Kalite farkı (önemli, RQ2):** Tek hamlede kazanılan pozisyonlarda `evaluated` etiketi ortalama ±0,97 ve işareti %99,99 doğru (yanlış oranı %0,007 / %0,005); `scored` etiketi ortalama yalnız +0,32 / −0,25 ve işareti %9,9 (ilk oyuncu sırada) / %16,7 (ikinci oyuncu sırada) oranında **yanlış** → `scored` gürültülü/zayıf bir değerlendirici (hipotez: rollout tabanlı tahmin; doğrulanmadı).
- **`evaluated` skor dağılımı (terminal olmayan 9M'in tamamı):** U şeklinde — %54,6'sı |skor| > 0,9; **tam 0 neredeyse yok** (%0,003); |skor| ≤ 0,1 yalnız %5,0; arası düzgün yayılmış. → Skor kesin bir çözücü (solver) değeri değil, sürekli bir tahmin; "beraberlik" sınıfı ancak bir eşikle tanımlanabilir.
- **Model hedefi önerisi:** skoru 3 sınıfa ayır (win / draw / loss, ör. eşik ±τ) → §7.3 sınıflandırıcıları ve `P(win) − P(loss)` arayüzü aynen kalır; ek olarak regresyon (skoru doğrudan tahmin) opsiyonel karşılaştırma. τ ve dosya seçimi Bartu'nun kararı.
- **Ayna çiftleri (tüm 10M, terminal olmayan 8.999.999 pozisyon; `data.mirror_group_ids`):** birebir tekrar **0**; ama **619.794 ayna çifti** var (1,24M pozisyon, %13,8 → 8.380.205 grup). Rastgele KFold bu çiftleri train/test'e böler → E4'ün ölçeceği sızıntı gerçek. Çift içinde skor farkı ortalama 0,069; çiftlerin %4,4'ünde skorun işareti bile farklı → skor kesin bir çözücü değeri değil (kesin değer olsaydı ayna çiftlerinde aynı olurdu).
- **Taktik ağırlık (yeni, 8 Ara):** `evaluated`'da bitmemiş pozisyonların **%41,0**'inde sıradaki oyuncu tek hamlede kazanabiliyor (`scored`'da %23,8). Veri seti "kolay" taktik pozisyonlara ağırlıklı → E2'de bu pozisyonlarda MLP hatası ~%0; zorluk geri kalan %59'da. Raporda sınırlama olarak yazılmalı (gerçek oyundaki pozisyon dağılımı farklı olabilir).
- Format bulguları `tests/test_data.py` içinde kilitli (yerçekimi, +1 önce oynar, skor ilk oyuncunun açısından). Tüm sayılar `python experiments/exp0_data_audit.py` (~30 sn) → `results/e0_data_audit.csv` ile yeniden üretiliyor.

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
- 2026-12-07 — Bartu — İskelet `main`'e commit'lendi ve private GitHub reposuna gönderildi; çalışma dalı `bartu/ml-models`. Üç veri dosyası indirildi, format ve skor perspektifi çözüldü (§12.1). Sıradaki: veri seçimi kararı (scored vs evaluated, asıl UCI) → `data.py`.
- 2026-12-07 — Bartu — 10M evaluated seçildi (§12), PR #1 açıldı. Ataberk ve Deniz için Türkçe ekip rehberi hazırlandı (Claude Docs: https://claude.ai/artifact/LTcxRbYJyjqRXpTYkPA5M7). Sıradaki: hedef değişken (τ) kararı → `data.py`.
- 2026-12-07 — Bartu — PR #1 merge edildi; görev dağılımı onaylandı. Hedef **ikili** seçildi (§12). E2 1M'de bitti: en iyi MLP (test AUC 0,982, 96 µs). E3 1k→8,8M bitti: MLP 0,921→0,993, LR 10k'dan sonra düz; F3 taslağı `results/figures/`. Final MLP 8,8M ile eğitildi (`models/final_mlp.joblib`, AUC 0,9927). `eval/learned.py` (`LearnedEval`) hazır. PR #2 açık (inceleme bekliyor). Not: E3/final test seti 200k ayna grubu = 214.876 pozisyon. Sıradaki: E4 sızıntı deneyi; model dosyalarını Deniz'e ulaştırma yolu; E5 için hangi modellerin gireceği kararı.
- 2026-12-08 — Bartu — UCI sorusu kapatıldı (indirilmeyecek, §12). PR #2 için Deniz (`mikorliva05`) reviewer olarak eklendi. Ataberk'in (`ataberkk24`) collaborator daveti hâlâ beklemede. Sıradaki: E4 sızıntı deneyi; ardından E5 model seçimi ve model dosyalarının paylaşımı (GitHub Release önerisi).
- 2026-12-08 — Bartu — **E4 bitti** (`exp4_leakage.py`, 250k örnek: 200k havuz + 50k ayna-gruplu hold-out, 2×2: {orijinal, ayna-augment} × {KFold, GroupKFold}, 5 model, ~3 dk). `data.mirror_augment` + 4 test (33/33). Bulgu: sızıntı **gerçek ama küçük ve modele bağlı** — augment+KFold'da CV, hold-out'u DT'de 0,0034 AUC, RF/HGB/MLP'de ~0,001, LR'de ~0 şişiriyor (doğru protokolde fark ~0,0003–0,0005 = gürültü). Sebep hipotezi: ayna, öznitelik uzayında aynı satır değil (42 hücre yer değiştiriyor, yalnız 8 mühendislik özelliği aynı) → sadece ezberleyen model faydalanır. Orijinal 250k örnekte doğal ayna çifti yok denecek kadar az (%0,3). Augmentasyon dürüst hold-out'ta en çok MLP'ye yarıyor (0,9685 → 0,9744). Sıradaki: E5 model seçimi, NB'yi `train_final_models.py`'ye ekle, model dosyalarını paylaş.
- 2026-12-08 — Bartu — **E5 modelleri hazır** (§12): `train_final_models.py`'ye NB eklendi; NB, LR, HGB 8,8M ile eğitildi (`results/final_models.csv`, test AUC: NB 0,8989 · LR 0,9592 · HGB 0,9800 · MLP 0,9927). Dört dosya toplam ~2,8 MB → paylaşmak kolay. Hepsi `LearnedEval` ile yükleniyor, anında kazanç pozisyonunda ±1,000 veriyor. Not: final HGB tek çağrıda ~640 µs (elle ölçüm; E2'deki 1M modelinden yavaş, muhtemelen daha çok ağaç). Sıradaki: model dosyalarını Deniz'e ulaştır (Release?), E2 kalanları (veri denetim CSV'si, F-CM, F2, hata analizi).
- 2026-12-08 — Bartu — GitHub Release `models-v1` açıldı (NB, LR, HGB, MLP; indirme test edildi, hash'ler aynı). Deniz'e indirme komutunu ilet.
- 2026-12-08 — Bartu — **E2 kalanları bitti:** `exp0_data_audit.py` → `e0_data_audit.csv` (§12.1'deki tüm sayılar artık CSV'den; düzeltmeler: evaluated 9.999.999 satır, tbrewer'da +1 önce oynar yalnız %74,4, etiket işareti %99,99 doğru, tam 0 skor %0,003; yeni: bitmemiş pozisyonların %41'i tek hamlede kazanç). `exp2_figures.py` → F2 tablo, F-CM, `f2_errors.png` (taslak; son stil 18 Ara). 36/36 test. Hata analizi: MLP hatası etiket belirsizliğinde toplanıyor (|skor| ≤ 0,1'de %43, > 0,9'da %0,8), tek hamle kazançta ~%0, oyun evresine göre düz (%6–8). Sıradaki: rapor bölümleri için yorumlar; Deniz/Ataberk entegrasyonu.
- 2026-12-08 — Bartu — Ders slaytlarıyla (W6, W7, W9, W10) karşılaştırma yapıldı; eksik 6 analizden ilk 3'ü kapatıldı: `exp2b_model_diagnostics.py` (final modeller, 214.876 test pozisyonu) → `e2b_metrics.csv` (W7.20 tam metrik seti: MLP balanced acc 0,9454, specificity 0,919), `e2b_calibration.csv` (W7.23: MLP ECE 0,005 / Brier 0,031 iyi kalibre; **NB çok kötü kalibre**, ECE 0,197 — bağımsızlık varsayımı kanıtları çift sayıyor), `e2b_importance.csv` (W9.30/36: `my_immediate_wins` tüm modellerde açık ara en önemli, AUC düşüşü ~0,24–0,31; MLP 42 hücreyi diğerlerinden çok daha fazla kullanıyor: 0,158 vs ~0,06). 40/40 test. Kalan 3 eksik (opsiyonel): doğrulama eğrisi (W7.17), MLP eğitim eğrisi (W10.28), MLP parametre sayısı (W10.29).
- 2026-12-08 — Bartu — Kalan 3 eksik de kapandı (`exp2c_curves_and_cost.py`, 1M pozisyon yalnız final eğitim havuzundan, test seti dokunulmadı): **doğrulama eğrisi** (W7.17) — karar ağacında doğrulama AUC'si derinlik 14'te tepe yapıyor (0,9531, E2'nin seçimiyle aynı), sonra düşüyor (aşırı öğrenme; 20+ derinlikte 0,9482); MLP'de büyüdükçe artıyor: 256-128-64 (E2 seçimi) 0,9818 → 512-256-128 0,9830, 512-256-128-64'te düzleşiyor → E2 ızgara kenarının bedeli ~0,0012 AUC, ama büyük ağ pozisyon başına ~3,5× işlem. **MLP eğitim eğrisi** (W10.28): 72 epoch, en iyi 69; durma sebebi aşırı öğrenme değil, kazancın 10 epoch boyunca 1e-4 altında kalması. **Model maliyeti** (W10.29): MLP 54.273 parametre, 0,22 MB FP32, 53.824 MAC/pozisyon; HGB 292 ağaç / 18.396 yaprak; LR 51 parametre. 43/43 test. Açık karar: büyük MLP (512-256-128) ile `models-v2` mi, mevcut model mi? (öneri: mevcut; hız avantajı).
- 2026-12-08 — Bartu — **Final MLP v2 (512-256-128)** 8,8M ile eğitildi (39 dk, 53 epoch): test AUC **0,9938** (v1 0,9927), doğruluk 0,9608 (v1 0,9571), balanced acc 0,9504, Brier 0,028, ECE 0,0038 (`final_models.csv`, `e2b_metrics.csv`). Şaşırtıcı bulgu (W10.29): v2 pozisyon başına 3,5× işlem yapıyor (189.568 vs 53.824 MAC) ama ölçülen `LearnedEval` tek çağrı süresi neredeyse aynı (~152 vs ~150 µs, `e2c_model_cost.csv`) → tek pozisyonda sabit maliyet (özellik çıkarma + scikit-learn çağrı yükü) baskın; teorik işlem sayısı ≠ ölçülen gecikme. E2b/E2c v2 ile yeniden üretildi; v1 MLP sonuçları git geçmişinde ve Release `models-v1`'de. Release `models-v2` açılıyor; README indirme komutu v2'ye güncellendi.
- 2026-12-15 — Bartu — **PR #2 incelemesi (Deniz) uygulandı:** `data.final_split` (tek test seti, her model seçiminden önce; indeksler eskisiyle aynı) ve `c4.mlp.GroupedEarlyStoppingMLP` (ayna gruplu erken durdurma). E2 havuzdan yeniden: ayarlar NB/DT/RF/HGB aynı, LR C=10, MLP 512-256-128-64 (CV 0,9814, test 0,9828). Final LR/MLP yeniden eğitildi: MLP v3 test AUC 0,9940, 79 epoch (en iyi 78), ECE 0,003, balanced acc 0,953. E3 (LR, MLP), E4, E2b, E2c yeniden üretildi: hikâye değişmedi (LR 10k'dan sonra 0,959; MLP 8,8M'de 0,9940; E4'te MLP şişmesi 0,0012; doğrulama eğrisinde MLP 512-256-128-64'te 0,9828, 512-256-128'den yalnız +0,0003 → neredeyse düz). Ölçülen `LearnedEval` çağrısı: MLP v3 ~135 µs, HGB ~641 µs (makine boşken). 49/49 test. Sıradaki: commit, Release `models-v3`, PR #2'de Deniz'e cevap ve yeniden inceleme isteği; PR #3 (Deniz) incelemesi.
- 2026-12-16 — Bartu — GitHub'da 14 Ara'dan beri hareket yok (PR #2 Deniz'in yeniden incelemesini, PR #3 Deniz'in cevabını bekliyor; Ataberk'in dalı/kodu repoda yok → E1/E5/E6 için kritik risk, ekibe yazılacak). **Rapor: Data bölümü taslağı** yazıldı (`report/04_data.md`, İngilizce, ~1.100 kelime; tüm sayılar `e0_data_audit.csv`, `final_models.csv`, `e2b_metrics.csv`'den) + **Şekil 1** ayna çifti görseli (`experiments/fig_mirror_pair.py` → `f_data_mirror_pair.png`, havuzdan gerçek bir çift; skorları −0,733 / −0,837 → etiket gürültüsünü de gösteriyor; slayt 5'te de kullanılabilir). Sıradaki: 5.3 Learned evaluation.
- 2026-12-16 — Bartu — Hocanın sonradan paylaştığı W11 (CNN, transfer learning) ve W12–14 (NLP, RL, XAI/güvenilir YZ) slaytları projeyle karşılaştırıldı: **yeni deney yok** (freeze), rapora bağlantı cümleleri eklenecek: W11.22/29 "önce böl, sonra artır" = E4 (ayna = yatay çevirme), W11.33 "aynı hasta tek bölümde" = ayna grupları (Data 4.4'e eklendi), W11.20 MAC/gecikme = E2c, W11.7 CNN vs MLP = 5.3 gerekçe + gelecek iş, W13.28 model tabanlı planlama = alpha-beta (Background/Discussion), W13 RL/self-play = gelecek iş, W14.38/45 = E2b, W14.44 dağılım kayması = Discussion sınırlaması, W14.46 tekrar üretilebilirlik kaydı = Appendix B. Q&A'ya eklenecek: "Neden CNN değil?", "Neden RL değil?".
- 2026-12-16 — Bartu — **Rapor: 5.3 Learned evaluation taslağı** (`report/05_3_learned_evaluation.md`, ~1.070 kelime): özellikler (`features.py`, W11 CNN gerekçesi), modeller ve seçim (Tablo 2: ızgaralar ve seçilen ayarlar, `e2_models.csv`), ayna gruplu erken durdurma (`mlp.py`), oyunda kullanım (`learned.py`, sadeleştirilmiş kod alıntısı, tek iş parçacığı notu). Kodun ne yaptığı ana metinde anlatıldı (hoca koşulu). Sıradaki: 7. Results: Models.
- 2026-12-16 — Bartu — **Rapor: 7.2 Results – Learned evaluation models taslağı** (`report/07_2_results_models.md`, ~1.100 kelime; B yöntemi: yorumlar önce Türkçe önerildi, Bartu onayladı). Tablo 3 (E2), Şekil 2 (F3 öğrenme eğrisi), Şekil 3 (F4 sızıntı), 7.2.4 (önem, kalibrasyon, hata analizi; şekilsiz). Ana mesajlar: AUC sıralamayı ölçer ve alpha-beta için önemli olan budur (Bartu'nun yorumu); RQ2 cevabı koşullu (büyük veri yalnız yüksek kapasiteli modele yarıyor: LR yanlılık, MLP az veride varyans); sızıntı küçük ve modele bağlı; MLP turnuva için en güçlü aday (RQ3 köprüsü). PR #3 (Deniz) onaylanıp merge edildi (`de02491`); fuzzy düzeltmesi ayrı PR'a bırakıldı. Sıradaki: Appendix A/B, 5.4 (Deniz'le), slayt 5–7.
- 2026-12-16 — Bartu — **Appendix B (reproducibility) taslağı** (`report/appendix_b_reproducibility.md`): W14.46'daki kayıt tablosu (veri sürümü + SHA-256, ayrımlar, modeller/release'ler, yazılım sürümleri, donanım Apple M5/16 GB, seed, metrikler, testler) + komut/çıktı/süre tablosu (E1/E5/E6 satırları Ataberk/Deniz için boş). README güncellendi: veri tablosu düzeltildi (10M ana veri, tbrewer yalnız denetim), deney tablosu süre sütunuyla yeniden düzenlendi, eski "Status" satırı kaldırıldı.
- 2026-12-16 — Bartu — Model denetimi (Claude Docs, git'e girmiyor) → iki iyileştirme uygulandı: ayna ortalamalı `LearnedEval` (varsayılan; testler 56/56) ve E2d aileler arası karşılaştırma (`e2d_evaluators.csv`, `e2d_opening.csv`, `f2d_evaluators.png`, `f2d_opening.png`). Dal `main` ile güncellendi (Deniz'in heuristik/fuzzy/plotting kodu). Rapor: 5.3.4'e ayna ortalaması, 7.2.5 (Şekil 4) eklendi; README ve Appendix B'ye E2d. Deniz'e haber verilecek: `LearnedEval` varsayılanı değişti. Açılış ısı haritası (`f2d_opening.png`) sunum için güçlü görsel.
- 2026-12-16 — Bartu — Deniz/Ataberk dokümanları v3 + ayna ortalaması + E2d ile güncellendi (git dışı). **Tarayıcı demosu** eklendi (`demo/server.py`, `demo/index.html`, demo-özel arama `demo/demo_search.py` + `tests/test_demo_search.py`); tarayıcıda oynanıp denendi (hamle, AI cevabı, skorlar, kazanma tespiti). MLP derinlik 5'te boş tahtada ~0,2 s, derinlik 6'da ~0,6 s.
- 2026-12-16 — Bartu — **Demo geliştirildi:** AI vs AI modu (iki değerlendirici, başlat/duraklat/tek hamle), süre bütçesi (iterative deepening, ulaşılan derinlik gösteriliyor; `best_move_timed`), bütün değerlendiricilerin pozisyon paneli (`/api/evaluate_all`), GIF dışa aktarma (`demo/gif.py` → `slides/demo_game_*.gif`, git-ignored). Tarayıcıda denendi: 0,25 s/hamlede MLP (kırmızı) heuristiği yendi; GIF 40 kare, ~0,7 MB. 63/63 test.
- 2026-12-16 — Bartu — **Demo, ikinci tur:** zorluk seviyeleri (Kolay NB d2 · Orta LR d4 · Zor MLP d6), ipucu düğmesi, modelin gördüğü 8 özellik + seçili modelin E2b permütasyon önemi (`/api/features`, `e2b_importance.csv`'den), pozisyon kodu (hamle dizisi kopyala/yükle; hatalı kod mesajı). Tarayıcıda denendi: `323242`'de ipucu engelleyen sütun 2'yi buldu (diğerleri −999).
- 2026-12-16 — Bartu — **Demo: değerlendirme grafiği** (`/api/history` → `evaluation_history`; her pozisyon için 7 değerlendiricinin statik değeri, çizgi grafik, üzerine gelince değerler) + `tests/test_demo_server.py` (6 test, sunucu yardımcıları). Bulgu (Deniz'e iletilecek): heuristik sıfır toplamlı değil — kırmızı merkez taşı varken `heuristic(b,1)=0,149`, `heuristic(b,2)=0` (merkez yalnız kendi taşını sayıyor, rakibin açık 2'lisi cezalandırılmıyor); negamax `eval(b,rakip) = −eval(b,ben)` varsayar. Ayrıca grafikte öğrenilmiş modellerin değeri sıra kimdeyse ona göre zikzak çiziyor.
- 2026-12-17 — Ataberk — Dal `ataberk/search` açıldı (Windows, uv + Py 3.11; main'de 26 test geçiyor, 3'ü 10M veri yok diye atlanıyor; ConnectX random vs negamax çalışıyor, `actTimeout=2`). eval_fn kuralı (a) minimax stili seçildi (§6.3). Testler önce yazıldı: `tests/test_board.py`, `test_search.py`, `test_agents.py`, `conftest.py` (şimdilik kırmızı). Sıradaki: `board.py` → `search.py` → `agents.py`, sonra E1.
- 2026-12-17 — Ataberk — `board.py`, `search.py`, `agents.py` yazıldı; tüm testler geçiyor (93 geçti, 3 atlandı). Ölçüm (heuristik, 10 rastgele pozisyon): ~35–44k düğüm/s; derinlik 7'de α-β ~45,8k, α-β+ordering ~10,3k düğüm/pozisyon. AB(derinlik 4)+heuristik Kaggle negamax'ı 10/10 yendi (iki renkte 5'er oyun). Ajanlar `agent.last_result` (SearchResult) bırakıyor (E6 için). Sıradaki: tüm eval'larla entegrasyon kontrolü, E1 + F1.
- 2026-12-17 — Ataberk — PR #4 (motor) açıldı. Entegrasyon: heuristik, Mamdani, Sugeno ve models-v3'teki 4 LearnedEval (PR #2 dalıyla) motorda çalışıyor; hepsi [-1, 1] içinde, tek hamlede kazancı buluyor, ConnectX'te hatasız oynuyor; LearnedEval `f(b,m) = −f(b,3−m)` tam. Kaba hız (bu makine, E6 değil): 1 s ID'de ulaşılan ortalama derinlik heuristik 7,6, MLP 4,8, HGB 4,0. **E1 koşuldu** → `results/e1_nodes.csv`, `e1_summary.csv`, F1 `f1_search_nodes.png` (50 pozisyon, derinlik 1–7, 3 yöntemin skorları her yerde eşit). Sıradaki: E1 PR'ı, rapor 5.1 için F1 yorumu (ekip birlikte).
- 2026-12-18 — Bartu — **PR #4 (motor) ve PR #5 (E1) incelenip merge edildi** (Ataberk). Doğrulama: main + #4 + #5 + #2 birlikte 138/138 test (veri ve models-v3 ile); E1 bu Mac'te yeniden çalıştırıldı, `e1_nodes.csv`'nin 950 satırında düğüm/hamle/skor birebir aynı (süreler ~2× hızlı → raporda "süre makineye bağlı" notu). Motorda öğrenilmiş eval'lar çalışıyor; boş tahtada 1 s ID ile derinlik heuristik 10, MLP 6, HGB 5 (elle ölçüm, CSV değil; E6 gerçek sayıyı verecek). Kural (a) heuristiğin sıfır toplamlı olmama sorununu kapattı. main bu dala alındı (yalnız günlük çakışması). Sıradaki: Deniz E5/E6 (artık engel yok), PR #2'nin yeniden incelemesi; demo ileride `search.py`'ye geçirilebilir.
- 2026-12-18 — Bartu — **Şekillerin son stili:** `plotting.py`'ye her değerlendiriciye sabit renk (`EVALUATOR_COLORS`, `color()`, `label()`; renk körlüğüne göre doğrulanmış 8 renk, RF/Dummy/Kaggle ajanları gri) eklendi — **Deniz: F5/F6'da `plotting.color(ad)` kullan**, böylece her model her şekilde aynı renk. Bartu'nun bütün şekil fonksiyonları ortak stile geçti; tek komut `python experiments/make_figures.py --with-data` hepsini CSV'lerden ~10 s'de yeniden çiziyor (sayılar değişmez). Düzeltmeler: doğrulama eğrisindeki "E2 choice" etiketi eskiydi (256-128-64) → artık `e2_models.csv`'den okunuyor (512-256-128-64); MLP eğitim şekli çift y ekseni yerine iki panel; önem şeklinde lejant sırası çubuklarla aynı; F4'te sızıntılı protokol kırmızı + taralı, doğru protokol mavi.
- 2026-12-19 — Bartu — Deniz PR #2'deki iki doğrulama düzeltmesini onayladı; bulduğu demo hatası düzeltildi: sunucu her POST'ta (varsayılan MLP) değerlendirici yüklüyordu → model dosyaları yokken oyun geçmişi çöküyordu. Artık yalnız `/api/move` ve `/api/evaluate` yüklüyor, eksik model anlaşılır 400 dönüyor; modeli olmayan zorluk seviyeleri devre dışı. Test: `test_endpoints_work_without_model_files` (canlı sunucu, boş model klasörü); 139/139. PR #6 (fuzzy) ve #7 (turnuva döngüsü) incelendi: test setinde (214.876) fuzzy AUC Mamdani 0,814→0,825, Sugeno 0,799→0,825, tam 0 payı %37,5→%4,3, çağrı ~44→15 µs (yerel ölçüm; #6 merge edilince **E2d yeniden çalıştırılacak**, rapor Şekil 4 / 7.2.5 güncellenecek). #7: açılışlar 49'dan tekrarsız, deneme koşusu bu Mac'te belirlenimci (724 hamle; PR'da 718 → makineler arası fark sorulacak). main + #6 + #7 + #2: 145/145.
- 2026-12-19 — Bartu — PR #6 (fuzzy) ve #7 (turnuva döngüsü) `main`'e merge edildi (#7'nin hedefi önce `main` yapıldı); `main` bu dala alındı. **E2d yeni fuzzy ile yeniden çalıştırıldı** (39 s): Mamdani AUC 0,825, Sugeno 0,825 (önce 0,814 / 0,799), tam 0 payı %4,3 (önce %37,5; heuristik %4,2), çağrı 14,9 / 12,8 µs; öğrenilmiş modellerin sayıları aynı. Açılışta fuzzy artık merkeze +0,125 veriyor (önce 0). Eski koşu `results/e2d_evaluators_fuzzy_v1.csv` olarak saklandı (rapordaki "önce" sayılarının kaynağı). Rapor 7.2.5, README, Appendix B güncellendi; `f2d_evaluators.png`'de üst üste binen fuzzy etiketleri düzeltildi.
- 2026-12-19 — Bartu — **Rapor kısaltıldı ve eksikler tamamlandı:** Data 1.143→587, 5.3 1.177→621, 7.2 1.403→878 kelime (tablolar ve yorum satırları dahil; Tablo 1 (veri adayları) ve hiperparametre tablosu metne/model tablosuna birleştirildi, model tablosu artık "Table 1", numaralar editörde). Yeni: `05_4_evaluation_protocol.md` (5.4.1 Bartu; 5.4.2 Deniz'e boş), `10_references.md` (19 kaynak; kullanılmayanlar son düzenlemede silinecek), `appendix_a_code.md` (6 alıntı, 226 satır, repodan birebir: features, alpha-beta, fuzzy, grouped MLP, LearnedEval, turnuva döngüsü). Appendix B'ye E1 ve deneme koşusu satırları. Sayı kontrolü (CSV'lere karşı ~35 sayı): tek düzeltme, CV–test farkı 0,0015 değil 0,0014.
- 2026-12-20 — Bartu — **Temiz kurulum kontrolü** (`main` sıfırdan klon, Py 3.11 venv, `requirements.txt`, `models-v3` README komutuyla, veri SHA-256 aynı): 146/146 test; E0, E1, E2 (23,5 dk), E2b, E2c maliyet, E2d, fuzzy şekli, E5 deneme koşusu ve `make_figures.py --with-data` yeniden çalıştı. Bütün sonuç sütunları git'tekiyle **birebir aynı**; yalnız süre sütunları farklı (E1 bu Mac'te ~2× hızlı, µs ±%4); F2/F3/F4/F-CM/ayna PNG'leri bayt bayt aynı. Bulunan iki eksik README ve Appendix B'ye yazıldı: E2b, E2'nin `e2_decision_tree.joblib`'ını istiyor (release'te yok); E2c'deki `mlp_v1`/`mlp_v2` satırları eski release'ler olmadan çıkmıyor (raporda kullanılmıyor). README'deki eski bilgiler düzeltildi (E1 süresi, deneme koşusu ve fuzzy şekli satırları, demo araması ayrı kalıyor). Yeniden çalıştırılmayanlar (uzun): E3, E4, E2c eğrileri, final model eğitimi.
- 2026-12-21 — Bartu — Ayna çifti şeklinin başlığı düzeltildi (Şekil 1 / slayt 5): gerçek oyun değeri aynı, ama veri setindeki tahmini skorlar farklı (−0,733 / −0,837). Seçilen çift ve skorlar değişmedi; 146/146 test. Sıradaki: şeklin yeni hâli slayt 5'e konacak; PR #11 merge edilince README ve Appendix B'deki E5/E6 satırları.
- 2026-12-21 — Bartu — **PR #11 (E5/E6, Deniz) incelenip merge edildi** (`7bfd5bd`): 7.056 oyun kayıtlardan yeniden oynatıldı, uyuşmazlık 0; CSV ve şekiller birebir yeniden üretildi. README ve Appendix B'deki E5/E6 satırları tamamlandı; 148/148 test. Açık kalanlar (Deniz): F5 panel başlıkları üstten kesik, E5 makinesinin işlemci modeli, rapor 5.2, 5.4.2, 7.3, 8, 9, Abstract ve slayt 8–10. Sıradaki: PR #9 onayı, sonra #10 ve #8.
- 2026-12-21 — Bartu — Appendix B'ye E5/E6 makinesinin işlemcisi eklendi (Intel Core i5-13500H; kaynak: Deniz'in slayt 9 notu, PR #8). Eşit derinlik turnuvası bu Mac'te yeniden koşuldu (yerel ölçüm, commit'lenmedi): 3.528 oyunun 3.268'i aynı, 260'ı farklı (259'unda Mamdani var; muhtemel sebep yuvarlama, kanıtlanmadı), sıralama aynı → raporda "her makinede birebir aynı" yazılmayacak. Slayt 8–10 PR #8'e geldi; dört düzeltme notu yorum olarak yazıldı. Sıradaki: PR #9 onayı; Deniz'in rapor bölümleri.
- 2026-12-21 — Bartu — F5'in üstten kesilen panel başlıkları düzeltildi (`exp5_tournament.py`: `bbox_inches="tight"`; sayılar aynı, 148/148 test). Slayt düzeltmeleri `bartu/slide-fixes` dalında, PR #8'in dalına ayrı PR olarak: slayt 5 yeni ayna şekli, slayt 5–7 konuşma notlarının son (2 dakikalık) hâli, slayt 7 birimi (AUC × 100), slayt 10'da fuzzy–NB "about equal". Sıradaki: PR #9 ve slayt PR'ı onayı, Deniz'in rapor bölümleri.
