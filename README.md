# English Grammar AI — Fine-tuning Project

Проект: QA-бот по английской грамматике на основе учебника *English Grammar in Use* (Raymond Murphy, 5th edition).

## Структура проекта

```
english_ai/
├── english_finetuning.ipynb    # Основной ноутбук (OCR → Датасет → Fine-tuning → Оценка)
├── english.pdf                 # Учебник English Grammar in Use (исходные данные)
├── english.txt                 # Извлеченный текст (OCR)
├── english_sft_dataset.json    # SFT датасет (342 QA пары)
└── .env                        # OPENAI_API_KEY (не включён в репозиторий)
```

---

## Pipeline

```
PDF (English Grammar in Use) → OCR (Docling + Surya) → Текст учебника
     ↓
LLM (GPT-4o-mini) → SFT датасет (342 QA пары)
     ↓
Qwen 2.5 3B + QLoRA → Fine-tuned модель
     ↓
Evaluation (BERTScore, BLEU)
```

---

## Технологии

| Компонент | Инструмент |
|-----------|-----------|
| OCR | Docling + Surya OCR |
| Генерация датасета | OpenAI GPT-4o-mini (async API) |
| Базовая модель | Qwen/Qwen2.5-3B-Instruct |
| Fine-tuning | QLoRA (LoRA rank=16, alpha=32) |
| Оценка | BERTScore, BLEU |
| Устройство | Apple Silicon (MPS) |

---

## Этапы проекта

### Этап 1: OCR и извлечение текста

Извлечение текста из PDF-сканов учебника с помощью Docling + Surya OCR:

- Извлечено **37,858 символов**
- Покрыты все грамматические разделы (Present/Past/Future, Modals, Passive, Articles, Prepositions, Phrasal Verbs и др.)

### Этап 2: Генерация SFT датасета

Параллельная генерация QA пар через GPT-4o-mini:

- **342 уникальных QA пары**
- Вопросы на русском языке по грамматике английского
- Типы вопросов: фактологические, сравнительные, примеры употребления

Примеры вопросов из датасета:
- *Что такое Present continuous?*
- *В чем разница между Present simple и Present continuous?*
- *Как образуется Past simple?*
- *Что такое Question tags?*
- *Какие слова используются в сравнительных степенях?*

### Этап 3: Fine-tuning

Дообучение Qwen 2.5 3B с QLoRA:

| Параметр | Значение |
|----------|----------|
| Базовая модель | Qwen/Qwen2.5-3B-Instruct |
| Метод | QLoRA (LoRA rank=16, alpha=32) |
| Обучаемых параметров | ~0.96% |
| Эпохи | 3 |
| Batch size (эффективный) | 8 (2 × 4 grad accum) |
| Learning rate | 2e-4 |
| Устройство | Apple M4 Pro (MPS) |

### Этап 4: Оценка

Сравнение базовой и дообученной модели на тестовых вопросах по грамматике:

| Модель | BERTScore F1 | BLEU |
|--------|--------------|------|
| Базовая (Qwen 2.5 3B) | — | — |
| Fine-tuned | — | — |

> Результаты заполняются после запуска ноутбука.

---

## Установка и запуск

### Требования

- Python 3.12+
- OpenAI API Key

### Установка зависимостей

```bash
pip install python-dotenv docling docling_surya \
            torch transformers peft trl datasets \
            bert-score sacrebleu matplotlib pandas openai
```

### Настройка

```bash
# Создайте .env файл с API ключом
echo "OPENAI_API_KEY=your-key-here" > .env
```

### Запуск

```bash
jupyter notebook english_finetuning.ipynb
```

Запускать ячейки последовательно:

1. **Cell 0** — конфигурация и загрузка переменных окружения
2. **Cell 1** — OCR (пропустить, если `english.txt` уже есть)
3. **Cell 2** — генерация SFT датасета (пропустить, если `english_sft_dataset.json` уже есть)
4. **Cell 3–8** — загрузка модели, QLoRA, обучение, визуализация loss
5. **Cell 9–15** — оценка и сравнение моделей
6. **Cell 16** — итоговая сводка

---

## Зависимости

```
torch >= 2.0.0
transformers >= 4.34.0
peft >= 0.9.0
trl >= 0.8.0
datasets >= 2.0.0
docling >= 2.0.0
docling_surya >= 0.1.0
surya-ocr >= 0.17.0
openai >= 1.12.0
python-dotenv >= 1.0.0
bert-score >= 0.3.13
sacrebleu >= 2.4.0
matplotlib >= 3.7.0
pandas >= 2.0.0
```

---

## Автор

Diaz Zhanabayev
