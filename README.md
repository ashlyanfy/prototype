# Прототип: Обнаружение аномалий физического уровня сети с ML

## Быстрый старт

### 1. Установка библиотек
Откройте терминал в VS Code и выполните:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn tensorflow xgboost
```

Или через файл:
```bash
pip install -r requirements.txt
```

### 2. Структура проекта
Создайте в VS Code папку проекта и поместите туда файлы:

```
prototype/
├── requirements.txt              ← библиотеки
├── step1_generate_dataset.py     ← генерация датасета
├── step2_eda.py                  ← графики анализа данных
├── step3_train_models.py         ← обучение 3 моделей
├── step4_degradation_simulation.py ← симуляция деградации
├── data/                         ← создастся автоматически
│   ├── network_physical_dataset.csv
│   └── model_comparison.csv
└── figures/                      ← создастся автоматически
    ├── 01_class_distribution.png
    ├── 02_correlation_matrix.png
    ├── 03_boxplot_parameters.png
    ├── ...
    └── 14_24h_monitoring.png
```

### 3. Запуск — по порядку!

```bash
python step1_generate_dataset.py
python step2_eda.py
python step3_train_models.py
python step4_degradation_simulation.py
```

### 4. Результаты
После запуска у вас будет:
- **data/** — датасет (10,000 записей) + таблица сравнения моделей
- **figures/** — 14 графиков для статьи

### 5. Графики для статьи
| Файл | Для какого раздела |
|------|--------------------|
| 01_class_distribution | Методология |
| 02_correlation_matrix | Результаты / EDA |
| 03_boxplot_parameters | Результаты |
| 04_distributions | Результаты |
| 05_anomalies_by_device | Результаты |
| 06_snr_vs_latency | Результаты |
| 07_feature_importance | Результаты (Random Forest) |
| 08_autoencoder_error | Результаты (Autoencoder) |
| 09_autoencoder_training | Результаты (Autoencoder) |
| 10_confusion_matrix_rf | Результаты |
| 11_roc_curves | Результаты (главный график) |
| 12_metrics_comparison | Результаты |
| 13_degradation_simulation | Результаты (ключевой эксперимент) |
| 14_24h_monitoring | Результаты / Обсуждение |
