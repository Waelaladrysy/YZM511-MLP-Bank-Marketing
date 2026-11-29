# YZM511 Ara Sınav Projesi - MLP ile Sınıflandırma

Veri: UCI Bank Marketing, `bank-additional.csv` (4119 gözlem).
Moro, S., Rita, P., Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

Ham veri repoda yok, `01_eda.ipynb` UCI'dan indiriyor.

## Çalıştırma sırası
1. `01_eda.ipynb`: seed, %80/%20 stratified split, EDA
2. `02_nested_cv.ipynb`: manuel ve random search, nested CV
3. `03_final_test.ipynb`: kilitli tahminler ve test sonuçları

## Seed
Öğrenci no. son 5 hane + 2026. Alt seed'ler `configs/seeds.json` içinde.

## Ortam
Google Colab. Kütüphane sürümleri `results/environment_01_eda.json` dosyasında.
