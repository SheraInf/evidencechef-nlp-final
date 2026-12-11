# EvidenceChef

Итоговый проект курса Natural Language Processing & LLMs, осень 2026. **Sherkhan Yerkebay, IT3-2401AI.**

EvidenceChef проверяет, достаточно ли данных от инструментов, чтобы ответить на вопрос о составе пищи или рецепте. Модель Qwen3-0.6B разбирает вопрос, а детерминированный слой проверяет сущность, единицы, основание измерения, конфликты значений и полноту рецепта. Отдельный эксперимент исследует оценку нутриентов по списку ингредиентов на опубликованном наборе FoodBench-QA.

На собственном тесте из 192 вопросов EvidenceChef получил 60,94% task success против 4,17% у Tool LLM; детерминированный контроль получил 100%. Отдельная модель для FoodBench-QA превосходит результаты [Chen et al., Table 2](https://arxiv.org/html/2604.25774v1) на том же открытом validation-разделении по четырём нутриентам. Это разные задачи и модели; скрытый конкурсный test FoodBench-QA не использовался. Числа и ограничения приведены в [отчёте](report/EvidenceChef_report.pdf) и [протоколе внешнего сравнения](BENCHMARK_AUDIT.md).

## Запуск в Colab

Откройте [EvidenceChef_Colab.ipynb](EvidenceChef_Colab.ipynb) через File → Upload notebook в Google Colab, выберите GPU в Runtime → Change runtime type и выполните Run all. Последняя ячейка скачивает архив результатов.

Исходники и компактный датасет встроены. Интернет нужен для установки библиотек и загрузки Qwen3-0.6B; ключи API не нужны. PyTorch от Colab сохраняется, чтобы не заменить CUDA-сборку CPU-версией.

Локально проверены синтаксис ячеек, хеши встроенных файлов, тесты и контрольный запуск. Запуск в облачной сессии Colab не выполнялся.

## Локальный запуск

Python 3.10+. Создайте отдельное окружение и выберите подходящую сборку PyTorch для своего устройства.

```text
python -m venv .venv
# Активируйте .venv для своей ОС.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_experiment.py --data data/test.jsonl --output results/my_test --mode all
python evaluate.py --data data/test.jsonl --output results/my_test
```

Без модели и дополнительных библиотек доступен контроль:

```text
python run_experiment.py --data data/dev.jsonl --output results/my_controls --mode controls
python evaluate.py --data data/dev.jsonl --output results/my_controls
```

Для пилота используйте development и `--groups 1`. Для возобновления повторите ту же команду с той же папкой. При изменении кода, данных, параметров или окружения укажите новую папку. Неполный запуск не оценивается как полный.

Модель: Qwen/Qwen3-0.6B, revision `c1899de289a04d12100db370d81485cdf75e47ca`, greedy decoding, seed 20261208, `enable_thinking=False`. Для существующего кэша доступны `--model-cache PATH --local-only`.

## Реализация и воспроизводимость

### Отдельный внешний benchmark

На опубликованном validation-разделении [CGU-ILALab FoodBench-QA](https://github.com/ila-lab/FoodBench-QA) отдельная ingredient-profile ridge-регрессия получила точность по допускам 87,05% для сахаров, 94,70% для белка, 83,47% для жира и 88,53% для насыщенных жиров. Это выше результатов [Table 2 публикации](https://arxiv.org/abs/2604.25774) на том же открытом разделении. Модель обучена только на train; параметры выбраны на внутреннем train/dev до одного validation-запуска. Официальный оценщик повторно подтвердил метрики. Это **не** оценка исходной системы EvidenceChef на FoodBench-QA и **не** скрытый конкурсный test. Подробности, ограничения и команды — в [BENCHMARK_AUDIT.md](BENCHMARK_AUDIT.md). Исходные данные авторов нужно загрузить отдельно по указанным там путям.

Для этого модуля нужен NumPy из `experiments/requirements.txt`. Результаты, хеши и предсказания включены в пакет; сырые внешние данные не перепакованы.

Для повторения эксперимента на машине с доступом к GitHub:

```text
python experiments/fetch_foodbench_qa.py
python experiments/fetch_foodbench_qa.py --verify-only
python experiments/foodbench_qa.py --phase dev
python experiments/foodbench_qa.py --phase test --mode mass --alpha 0.01
python -m experiments.audit_foodbench_qa
```

Загрузчик сверяет Git blob SHA-1 с зафиксированным протоколом и прекращает работу, если файлы авторов изменились.

| Файл | Назначение |
|---|---|
| [evidencechef.py](evidencechef.py) | Контракты, инструменты-снимки, парсер, валидация и prompts |
| [run_experiment.py](run_experiment.py) | Inference, возобновление и provenance |
| [evaluate.py](evaluate.py) | Строгое оценивание и групповой bootstrap |
| [build_dataset.py](build_dataset.py), [DATASET_CARD.md](DATASET_CARD.md) | Сборка, происхождение и ограничения данных |
| [build_notebook.py](build_notebook.py) | Сборка автономного ноутбука |
| [build_report.py](build_report.py) | PDF, TeX и Markdown из полного test-прогона |
| [RELATED_WORK.md](RELATED_WORK.md), [references.bib](report/references.bib) | Первоисточники и опубликованные результаты |

В данных 24 исходных продукта USDA: development 96 вопросов/8 групп, test 192/16. Половина вопросов требует отказа. Пищевые значения реальные и доступны по CC0; вопросы, рецепты и повреждения записей созданы программно. Шаблоны встречаются в обоих split, исходные продукты — нет. Инструменты локально воспроизводят снимки, живые API не вызываются.

Сравниваются Rule control, EvidenceChef, Tool LLM, Direct LLM и десять абляций. Tool LLM и EvidenceChef используют один LLM-план и одинаковые записи; Direct LLM имеет меньше сведений. Gold и служебные поля не передаются моделям. Публикуются task success, coverage, ошибки, отказы и интервалы по группам.

Отчёт собран по [шаблону курса в Overleaf](https://www.overleaf.com/project/5ec4dc1485a4c10001541efd): сохранены его структура разделов, стандартный класс `article`, стиль библиографии `apalike` и таблицы результатов. Для повторной сборки PDF нужен установленный Tectonic; при первом запуске он загружает стандартные файлы TeX:

```text
python build_report.py --results results/test_main --repository https://github.com/SheraInf/evidencechef-nlp-final --date "11 December 2026"
```

Команда создаёт `report/main.tex`, `report/report.md` и PDF из одного набора результатов. Ссылка на код в аннотации PDF кликабельна.

## Материалы

- [Отчёт PDF](report/EvidenceChef_report.pdf) и [текст отчёта](report/report.md).
- [Описание собственного набора данных](DATASET_CARD.md).
- [Сравнение с работами по теме](RELATED_WORK.md) и [протокол FoodBench-QA](BENCHMARK_AUDIT.md).
- [Происхождение внешних данных](THIRD_PARTY_NOTICES.md).

Эксперимент на собственном наборе использует шаблонные вопросы и локальные снимки инструментов. Он не проверяет свободный диалог, живые API и медицинские рекомендации. Результат на открытом FoodBench-QA validation не является результатом скрытого конкурса.
