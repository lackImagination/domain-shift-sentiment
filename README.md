# Влияние доменного сдвига на качество моделей анализа тональности

Курсовой проект по курсу NLP. Исследование устойчивости различных подходов к классификации тональности текста при смене домена.

## Задача

**Domain shift** — ситуация когда модель обучается на одном домене, а тестируется на другом. Мы обучаем модели на отзывах с маркетплейса (RuReviews) и проверяем как они работают на трёх принципиально других доменах.

## Домены

| Датасет | Домен | Роль | Размер |
|---|---|---|---|
| RuReviews | Маркетплейс (одежда) | Train | 6K (сэмпл) |
| SentiRuEval-2016 (banks) | Банки, Twitter | Test | ~12.7K |
| SentiRuEval-2016 (telecom) | Телеком, Twitter | Test | ~10.9K |
| Linis-Crowd | Блоги | Test | ~3.3K |

## Подходы

1. **TF-IDF + LogReg** — классический baseline
2. **rubert-tiny2** — дообучение предобученной языковой модели
3. **LLM zero-shot / few-shot / CoT** — GigaChat-Pro, llama-3.3-70b, llama-3.1-8b
4. **Data Augmentation** — генерация синтетических примеров через GigaChat

## Результаты

| Подход | Banks | Telecom | Linis | Avg |
|---|---|---|---|---|
| TF-IDF + LogReg | 0.395 | 0.392 | 0.334 | 0.374 |
| ruBERT fine-tuned | 0.382 | 0.431 | 0.373 | 0.395 |
| BERT + аугментация | 0.444 | 0.492 | 0.407 | 0.448 |
| **LLM zero-shot (GigaChat)** | **0.812** | **0.853** | **0.469** | **0.711** |

## Структура репозитория

```
domain-shift-sentiment/
│
├── notebooks/
│   ├── 01_data_analysis.ipynb       # EDA: загрузка данных, анализ
│   ├── 02_preprocessing.ipynb       # Предобработка, сплиты
│   ├── 03_classical_models.ipynb    # TF-IDF + LogReg
│   ├── 04_bert_finetuning.ipynb     # Fine-tuning rubert-tiny2
│   ├── 05_llm_prompting.ipynb       # Zero-shot, few-shot, CoT
│   ├── 06_llm_augmentation.ipynb    # Data augmentation
│   └── 07_results_analysis.ipynb    # Финальный анализ и выводы
│
├── data/
│   └── augmented/
│       └── augmented_gigachat.csv   # Синтетические данные от GigaChat
│
├── results/
│   ├── tables/                      # CSV с результатами экспериментов
│   └── figures/                     # Графики
│
├── requirements.txt
└── README.md
```

## Воспроизведение

```bash
# 1. Установить зависимости
pip install -r requirements.txt

# 2. Запускать ноутбуки по порядку: 01 → 02 → 03 → 04 → 05 → 06 → 07

# Для ноутбука 05 нужны API ключи:
# - GigaChat: https://developers.sber.ru/studio
# - Groq: https://console.groq.com
```

**Важно:** ноутбуки 01–02 скачивают датасеты автоматически. Ноутбук 06 читает готовый файл `data/augmented/augmented_gigachat.csv` из репозитория — API для генерации не нужен.

## Ключевые выводы

- LLM zero-shot принципиально устойчивее к domain shift — Avg F1=0.711 против 0.374 у TF-IDF
- BERT не решает проблему автоматически при маленькой обучающей выборке (4716 примеров)
- Аугментация через LLM помогает BERT (+0.053 Avg F1), но вредит TF-IDF (−0.037)
- Генерация с нуля лучше перефразировки — не тащит за собой лексику исходного домена
- Linis (блоги) — самый сложный домен для всех подходов из-за тройного сдвига: лексика, длина, жанр
