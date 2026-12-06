# YZM511 Ara Sınav Projesi - MLP ile Sınıflandırma

Bank Marketing verisinde (UCI, `bank-additional.csv`, 4119 gözlem) vadeli mevduat kabulünün PyTorch MLP ile tahmini. Fold içi ön işleme, 6 manuel (M1-M6) ve 6 random search (R1-R6) konfigürasyonu, 3x3 nested CV, Logistic Regression ve Dummy referansları, kilitli bağımsız test.

Rapor: `YZM511_Rapor.pdf`

Veri: Moro, S., Rita, P., Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

Ham veri repoda yok. `01_eda.ipynb` dosyayı UCI'dan indirip `data/bank-additional.csv` olarak kaydediyor; 02 ve 03 bu dosyayı kullanıyor.

## Kurulum
```
pip install -r requirements.txt
```

## Çalıştırma sırası
1. `01_eda.ipynb`: veri kontrolü, kopya satırlar, %80/%20 stratified split (`results/dataset_split.csv`), EDA, hipotezler
2. `02_nested_cv.ipynb`: fold içi ön işleme, M1-M6 ve R1-R6, 3x3 nested CV, development üzerinde nihai seçim
3. `03_final_test.ipynb`
   - Bölüm A: nihai model (M2, 3 init seed), LR ve Dummy, `test_predictions_locked.csv` (test etiketleri okunmadan)
   - Bölüm B: test metrikleri, seed kararlılığı, bootstrap %95 CI, ROC/PR, confusion matrix, hata analizi
4. `rapor_sekilleri.py`: rapordaki akış şeması ve mimari şekli (`figures/flow_split_nested_cv.png`, `figures/mlp_architecture.png`)

Bölüm A, kilitli dosya zaten varsa üzerine yazmıyor ve hata veriyor. Bölüm A'yı baştan çalıştırmak için önce `results/test_predictions_locked.csv` silinmeli. Bölüm B kilitli dosyanın commit edilmiş hâliyle aynı olduğunu kontrol ediyor.

## Commit sırası
| Commit | İçerik |
|---|---|
| `3c91179` | EDA ve stratified split |
| `2539217` | Konfigürasyonlar (nested CV öncesi sabitlendi) |
| `8038c97` | Nested CV sonuçları ve development üzerinde seçim |
| `49e82d8` | Nihai model ve kilitli test tahminleri (test etiketleri okunmadan) |
| `6df37d3` | Test metrikleri ve analizler |

## Seed
Temel seed = öğrenci no. son 5 hane + 2026 = 14927. Alt seed'ler sabit ofsetlerle türetildi (`configs/seeds.json`). Nihai model için init seed'ler 14929 (ana), 15029, 15129.

## Ortam
- 01: Google Colab, CPU (`results/environment_01_eda.json`)
- 02 ve 03: Windows 10, 16 çekirdek CPU, GPU yok (`results/environment_02_nested_cv.json`, `results/environment_03_final_test.json`)

## Ana çıktılar
- `results/`: dataset_split.csv, manual_search_results.csv, random_search_results.csv, outer_cv_results.csv, outer_cv_summary.csv, dev_selection_results.csv, final_hyperparameters.json, test_predictions_locked.csv, test_metrics.csv, bootstrap_ci.csv, seed_stability_results.csv, error_analysis.csv, training_logs/
- `models/`: nihai MLP ağırlıkları (3 seed), ön işleme nesneleri, LR ve Dummy
- `figures/`: raporda kullanılan şekiller
- `configs/`: konfigürasyonlar, arama uzayı, eğitim ayarları, seed'ler
