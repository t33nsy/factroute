# FactRoute. Запуск и устройство прототипа

Команды выполняются в PowerShell из папки `prototype`, кроме раздела с полным экспериментом. В Linux и macOS вместо `.venv\Scripts\Activate.ps1` используется `source .venv/bin/activate`. Для учебных экспериментов проверена среда Python 3.12. Рабочий язык утверждений — английский.

## 1. Знакомство без сети и GPU

```powershell
python -m factcheck_research.prototype --demo
python -m factcheck_research.prototype --help
python evaluate.py
python compare_modes.py
python replay.py
python -m unittest discover
```

Демо использует фиксированные ответы сервисов. Для проверки новых фактов нужен живой режим. Первые две таблицы результатов относятся к разным опытам. В evaluate.py проверяются версии графового модуля, включая повторный анализ. В compare_modes.py воспроизводятся четыре режима с общими результатами двух ветвей. В replay.py пересчитываются macro-F1 и числа верных и ошибочных вердиктов для 17 исходных конфигураций на 200 фактах и шести условий сквозного эксперимента. Ответы моделей при пересчете не генерируются.

## 2. Живой локальный запуск

Для локального Qwen необходим Ollama. При отсутствии запущенного сервера в отдельном терминале выполняется `ollama serve`. Модель загружается один раз командой `ollama pull qwen3:4b-instruct`. Для Wikimedia требуется идентификатор приложения с действующим контактом. В примере указан адрес проекта. Для собственной копии указывается собственный контакт.

```powershell
$env:WIKIDATA_USER_AGENT = 'FactRoute/0.1 (https://github.com/t33nsy/factroute)'
$opts = @('--llama-url','http://127.0.0.1:11434/v1','--model','qwen3:4b-instruct','--search-provider','wikipedia')
python closed_book.py --claim "Marie Curie was born in Warsaw."
python -m factcheck_research.prototype @opts --mode hybrid --claim "Marie Curie was born in Warsaw."
python -m factcheck_research.prototype @opts --mode graph-only --graph-repair --claim "Ada Lovelace was born in 1815."
python -m factcheck_research.prototype @opts --mode web-only --claim "Paris is the capital of Italy."
python -m factcheck_research.prototype @opts --answer-file example.txt --question "Who was Marie Curie?" --extractor few
```

Переменная opts действует в текущем терминале. Флаг --claim можно повторять. Для --answer-file нужен обычный текст UTF-8. Входной файл и отдельные утверждения взаимно исключаются. По умолчанию CLI использует сервер на порту 8080 и Tavily. Параметры выше переключают его на Ollama и английскую Википедию. Для Tavily нужен TAVILY_API_KEY. Для удаленного генератора предусмотрены --backend openai --model MODEL_NAME и OPENAI_API_KEY. Ключи задаются через окружение. Внешний поиск получает запрос, а удаленный генератор получает переданные тексты.

Команда closed_book.py служит контрольным вариантом Qwen без поиска. Она принимает готовые утверждения и возвращает метки без свидетельств.

### Независимые настройки

| Параметр | Варианты |
|---|---|
| --mode graph-only | Только Wikidata. При недостатке данных возвращается NEI |
| --mode web-only | Поиск для каждого утверждения |
| --mode hybrid | Сначала граф. Если граф не решил задачу, выполняется поиск |
| --mode routed | MiniLM и MLP выбирают граф для rule, прямой поиск для text и compound |
| --verifier llm | Генеративный вердикт с проверкой цитаты. Вариант по умолчанию |
| --verifier base | Исходный совместный энкодер MiniLMv2 |
| --verifier tuned | Энкодер с двумя дообученными блоками и новой классификационной головой |
| --extractor default | Стандартное извлечение из ответа с полем span |
| --extractor zero, few, two | Локальный Ollama, соответственно инструкция, два примера или восстановление контекста перед разбиением |

В CLI для --extractor передается одно значение. Экспериментальные способы извлечения обращаются к /api/generate. При подаче --claim извлечение пропускается. Выбор NLI влияет только на текстовую ветвь. Для прямого web-only с NLI и готовым --claim генератор не вызывается. В гибриде Qwen остается нужен для обработки графа. Счетчики llm_requests не включают инференс NLI.

## 3. Установка расширений и запуск NLI

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python experiments/assets.py model
python smoke.py
python -m factcheck_research.prototype @opts --mode hybrid --verifier tuned --extractor few --answer-file example.txt
python -m factcheck_research.prototype @opts --mode routed --verifier tuned --claim "The Album was released in 2020."
```

При первом запуске smoke.py или routed загружается ONNX-энкодер маршрутизатора. Каталог с готовыми model.onnx и tokenizer.json можно задать через --encoder. Для мини-теста используются локальные свидетельства и реальные веса. Пустая выдача, отсутствие определенного вердикта с оценкой от 0,8 или конфликт уверенных свидетельств приводят к NEI. Выходы модели в reason упорядочены как REFUTED, SUPPORTED, NEI. Это оценки модели, их калибровка требует отдельной проверки.

Базовые файлы загружаются в experiments/model. Ключ --nli-model позволяет задать другой каталог с той же базовой моделью. В factcheck_research/weights хранятся только измененные параметры пятого и шестого блоков и головы. Они восстановлены из лучшей эпохи эксперимента на 24 000 парах. Полный файл tuned.pt для обычного запуска не нужен. Результаты эксперимента с 12 000 парами сохранены отдельно в original_fever.csv и original_summary.csv. При повторном обучении новые веса не заменяют поставляемую версию автоматически.

## 4. Исследовательский запуск

Требуется CUDA с поддержкой BF16, проверено на RTX 5070 с PyTorch 2.11.0+cu128. До установки зависимостей эксперимента необходимо установить сборку PyTorch для своей видеокарты. Для указанной конфигурации подходит следующая последовательность в активной среде.

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r experiments/requirements.txt
python experiments/assets.py all
python -c "import torch; print(torch.cuda.is_available(),torch.cuda.is_bf16_supported())"
cd experiments/full
python train.py
python extract.py
python align.py
python match.py
python collect.py graph
python collect.py web
python end.py
python audit.py
python plots.py
```

Первые два результата проверки CUDA должны быть True. Для повторного прогона без обучения можно пропустить train.py. Тогда end.py использует комплектные параметры при отсутствии локального tuned.pt. Для plots.py необходим history.csv от обучения или копия из ../../reports. Для extract.py и collect.py graph используется локальный Ollama на 11434. Для collect.py задается WIKIDATA_USER_AGENT, как в разделе 2. Повторный сбор обращается к внешним источникам, поэтому результаты могут измениться. Каталоги parts, align, web и graph служат локальным кешем. После изменения подсказок или моделей требуется отдельная чистая копия для запуска.

В эксперименте сравниваются пять методов извлечения, включая готовую сегментацию и фильтрацию по исходному ответу. Они доступны в исследовательских скриптах. Каждое сопоставление проверяется внутри одного ответа с учетом цифровых значений, близости MiniLM и двустороннего следования. После этого выбираются пары без повторов. В оценке участвуют 620 размеченных фактов, из которых 595 имеют бинарную метку. Отсутствие пары снижает полноту. При дроблении факта на несколько частей автоматическая оценка может быть занижена.

## 5. Карта файлов и результаты

| Файл | Назначение |
|---|---|
| factcheck_research/prototype.py | CLI, API и учет вызовов |
| factcheck_research/pipeline.py | Маршрут одного утверждения, переход между источниками |
| factcheck_research/atomic.py | Экспериментальные подсказки Qwen |
| factcheck_research/wikidata_verifier.py | Проверка свойств и значений в Wikidata |
| factcheck_research/web_search.py | Поисковый запрос и вводные фрагменты статей |
| factcheck_research/claim_router | Выбор источника с помощью MiniLM и MLP |
| factcheck_research/nli.py | Верификация по найденным фрагментам |
| reports/pilot.csv | Сравнение двух объемов обучения на 200 утверждениях |
| reports/extraction.csv | Пять методов, три порога сопоставления |
| reports/end.csv | Три режима на эталонном и автоматическом входе |
| reports/verdicts.csv | 3720 строк без полных текстов ответов и поисковой выдачи |

![Обучение](reports/learning.png)
![Извлечение](reports/methods.png)
![Сквозной эксперимент](reports/pipeline.png)

Исходные материалы доступны в [Factcheck-Bench](https://github.com/yuxiaw/Factcheck-GPT/tree/a9e6a04a953ad880806529c504a679dd1ad06528), [FEVER-NLI](https://huggingface.co/datasets/pietrolesci/nli_fever), [MiniLMv2 NLI](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) и [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Хеши внешних файлов для обучения и анализа хранятся в experiments/assets.json. Контрольная оценка FEVER получена на 3000 парах из dev, а не на скрытом тесте.
