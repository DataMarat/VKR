# FINLAB ML Service

Сервис прогнозирования (ML) предназначен для двух связанных задач:

- **онлайн-инференс** по подготовленному временному ряду через HTTP API;
- **офлайн-эксперименты** и сохранение воспроизводимых артефактов обучения, оценки и walk-forward валидации.

Сервис написан на **FastAPI**, запускается в Docker и взаимодействует с внешними компонентами по HTTP. Источник исторических данных — сервис **marketdata**.

---

## 1. Назначение и границы ответственности

### Что делает сервис

- получает исторические дневные свечи из `marketdata` для offline-пайплайнов;
- обучает baseline- и NN-модели на временных рядах;
- сохраняет NN-артефакты (`state_dict` + `meta.json`);
- считает offline-метрики качества;
- выполняет walk-forward validation;
- предоставляет HTTP endpoint `/api/v1/predict` для инференса по уже подготовленному входному ряду `closes`;
- при включении internal API регистрирует скрытые endpoint'ы `/baseline/predict`, `/nn/predict`, `/compare/predict`.

### Что сервис не делает

- не подключается к БД напрямую;
- не реализует торговую логику, бэктестинг, PnL, Sharpe и portfolio analytics;
- не оркестрирует массовые прогоны по всем тикерам сам по себе;
- не является источником рыночных данных, а использует внешний `marketdata`.

---

## 2. Конфигурация окружения

### 2.1 Обязательные переменные

- `MARKETDATA_BASE_URL` — базовый URL сервиса `marketdata`, например `http://marketdata:8002`.

### 2.2 Общие переменные

- `GLOBAL_SEED` — глобальный seed воспроизводимости, по умолчанию `42`.
- `LOG_LEVEL` — по умолчанию `INFO`.
- `LOG_FORMAT` — `json` или `text`, по умолчанию `json`.
- `REQUEST_ID_HEADER` — имя header для request id, по умолчанию `X-Request-Id`.
- `HTTP_TIMEOUT_SECONDS` — общий HTTP timeout, по умолчанию `20`.
- `MARKETDATA_TIMEOUT_SECONDS` — timeout для запросов к `marketdata`, по умолчанию `20`.
- `MARKETDATA_INGEST_API_KEY` — опциональный ключ ingest API.
- `ENABLE_INTERNAL_API` — `true|false`, по умолчанию `false`.

### 2.3 Параметры baseline

- `BASELINE_MODEL_VERSION` — по умолчанию `baseline-v1`.

### 2.4 Параметры NN и их фактические дефолты

Подтверждено кодом и runtime-конфигурацией:

- `NN_RNN_TYPE=gru`
- `NN_HIDDEN_SIZE=64`
- `NN_WINDOW_SIZE=60`
- `NN_DROPOUT=0.0`
- `NN_MAX_EPOCHS=50`
- `NN_BATCH_SIZE=32`
- `NN_LR=0.001`
- `NN_EARLY_STOPPING_PATIENCE=5`
- `NN_SEED=42` — устаревший alias, рекомендуется `GLOBAL_SEED`

---

## 3. Быстрый старт

```bash
export MARKETDATA_BASE_URL="http://marketdata:8002"
docker compose up -d ml
docker compose logs -f ml
```

### Healthcheck

```bash
curl -s http://localhost:18001/health
# {"status":"ok"}
```

---

## 4. HTTP API

## 4.1 Публичный endpoint `/api/v1/predict`

В **текущей реализации** публичный endpoint работает не от ссылки на актив и период, а от **уже подготовленного входного ряда `closes`**.

### Request body

```json
{
  "model_type": "baseline",
  "model_name": "moving_average",
  "ticker": "GAZP",
  "horizon_days": 7,
  "window_size": 60,
  "closes": [170.1, 171.3, 169.8, 172.4, 173.0, 174.2],
  "model_version": null,
  "params": {
    "ma_window": 5
  }
}
```

### Поля запроса

- `model_type` — `baseline` или `nn`.
- `model_name`:
  - для baseline: `naive` или `moving_average`;
  - для nn: служебное имя модели, обычно согласованное с artifact metadata.
- `ticker` — тикер актива.
- `horizon_days` — горизонт прогноза, `>= 1`.
- `window_size` — длина входного окна; для NN должна совпадать с `window_size` артефакта.
- `closes` — список исторических значений close, уже подготовленных на стороне клиента.
- `model_version` — обязателен для `nn`, так как по нему ищется артефакт.
- `params.ma_window` — используется baseline-веткой при `moving_average`.

### Response body

```json
{
  "ticker": "GAZP",
  "model_type": "baseline",
  "model_name": "moving_average",
  "horizon_days": 7,
  "predicted_prices": [173.82, 173.82, 173.82, 173.82, 173.82, 173.82, 173.82],
  "metadata": {}
}
```

### Ответ для NN

Для `model_type="nn"` в `metadata` возвращаются параметры артефакта:

```json
{
  "ticker": "GAZP",
  "model_type": "nn",
  "model_name": "gru",
  "horizon_days": 7,
  "predicted_prices": [174.3, 174.9, 175.2, 175.0, 175.7, 176.1, 176.4],
  "metadata": {
    "model_version": "gazp-gru-h7-w60-hs64-2018-01-01-2025-12-31-...",
    "target_space": "price",
    "window_size": 60,
    "horizon_days": 7,
    "feature_mean": 207.75247192382812,
    "feature_std": 57.88395309448242
  }
}
```

### Ошибки `/api/v1/predict`

- `400`:
  - `model_type must be one of: baseline, nn`
  - `model_version is required for nn predictions`
  - `window_size mismatch`
  - `horizon_days mismatch`
  - `insufficient closes for inference window`
- `404` — артефакт не найден
- `500` — ошибка исполнения или некорректный артефакт

### Важное замечание

В репозитории присутствуют альтернативные pydantic-схемы с полями `asset`, `date_from`, `date_to`, `model`, однако в текущей сборке `FastAPI` подключён именно роутер `app.api_v1.predict`, то есть фактический контракт `/api/v1/predict` описан выше.

---

## 4.2 Internal endpoints

При `ENABLE_INTERNAL_API=true` дополнительно регистрируются скрытые endpoint'ы:

- `POST /baseline/predict`
- `POST /nn/predict`
- `POST /compare/predict`

Они:

- не включаются в OpenAPI;
- требуют internal token;
- предназначены для внутренней отладки и сравнительных запусков.

---

## 5. Работа с marketdata

### 5.1 Read API свечей

Offline-пайплайны получают свечи через `marketdata` read API.

Типовой запрос:

```text
GET {MARKETDATA_BASE_URL}/api/v1/candles/1d/{ticker}
```

Используемые query-параметры:

- `asset_type`
- `exchange`
- `currency`
- `from`
- `to`
- `order`
- `format`

Фактически для ML-логики критичны:

- `ts`
- `close`

### 5.2 Ingest API

Документация и часть инфраструктурного кода предполагают наличие ingest API для записи прогнозов, однако основной фокус текущего сервиса и подтверждённых экспериментов — это **offline pipelines и artifact-based inference**.

---

## 6. Baseline модель

### Поддерживаемые методы

- `naive`
- `moving_average`

### Метрики

- `MAE`
- `RMSE`
- `MAPE`
- `Directional Accuracy`

### Политика расчёта

- `MAPE` использует policy `masked_y_eq_0`.
- `Directional Accuracy` считается как совпадение направления изменения факта и прогноза относительно предыдущего наблюдения.

---

## 7. Neural Network модель

### Архитектуры

Поддерживаются:

- `gru`
- `lstm`

Фактически подтверждённые runtime-запуски в текущем экспериментальном контуре выполнены для:

- `gru`

### Пространство целевой переменной

NN-ветка работает в пространстве:

- `target_space = price`

Это подтверждено содержимым `meta.json` сохранённых артефактов.

### Формирование supervised samples

В основном NN pipeline используется следующая логика:

- входное окно: `X_i = values[i : i + window_size]`
- целевой вектор: `Y_i = values[i + window_size : i + window_size + horizon]`

То есть модель получает **окно из прошлых цен** и предсказывает **вектор будущих цен длиной `horizon_days`**.

### Стандартизация

Для NN применяется train-based стандартизация:

- `feature_mean`
- `feature_std`

Эти параметры сохраняются в `meta.json` и используются при инференсе.

---

## 8. Offline pipelines (CLI)

## 8.1 Baseline evaluate

Фактический CLI-контур:

```bash
python -m app.pipelines.evaluate \
  --ticker GAZP \
  --exchange moex \
  --asset-type stocks \
  --currency RUB \
  --date-from 2018-01-01 \
  --date-to 2025-12-31 \
  --horizon-days 7 \
  --baseline-method moving_average \
  --ma-window 5 \
  --seed 42 \
  --out artifacts/reports/baseline_gazp_full_h7.json
```

### Форма baseline report

```json
{
  "run_id": "...",
  "created_at": "2026-04-03T07:38:40.360189+00:00",
  "asset": {
    "exchange": "moex",
    "asset_type": "stocks",
    "ticker": "GAZP",
    "currency": "RUB"
  },
  "dataset": {
    "date_from": "2018-01-01",
    "date_to": "2025-12-31",
    "split": {
      "train_ratio": 0.7,
      "val_ratio": 0.15,
      "test_ratio": 0.15
    },
    "window_size": null,
    "horizon_days": 7
  },
  "model": {
    "kind": "baseline",
    "method": "moving_average",
    "params": {
      "ma_window": 5
    },
    "version": "baseline-v1"
  },
  "metrics": {
    "mae": 8.271714285714292,
    "rmse": 8.339179233336719,
    "mape": 0.06024406038945541,
    "directional_accuracy": 0.42857142857142855
  },
  "notes": {
    "mape_policy": "masked_y_eq_0",
    "directional_accuracy_def": "sign(y[t]-y[t-1]) vs sign(yhat[t]-y[t-1])"
  }
}
```

### Что это означает

Для baseline holdout подтверждён split:

- train `70%`
- val `15%`
- test `15%`

---

## 8.2 NN train

Типовой запуск:

```bash
python -m app.pipelines.train_nn \
  --ticker GAZP \
  --exchange moex \
  --asset-type stocks \
  --currency RUB \
  --date-from 2018-01-01 \
  --date-to 2025-12-31 \
  --horizon-days 7 \
  --window-size 60 \
  --rnn-type gru \
  --hidden-size 64 \
  --dropout 0.0 \
  --max-epochs 50 \
  --batch-size 32 \
  --lr 0.001 \
  --patience 5 \
  --seed 42
```

Типовой результат в stdout:

```text
[OK] saved nn artifact: /app/artifacts/models/GAZP/gazp-gru-h7-w60-hs64-2018-01-01-2025-12-31-<uuid>
```

### Форма `meta.json`

```json
{
  "model_version": "gazp-gru-h7-w60-hs64-2018-01-01-2025-12-31-...",
  "model_type": "nn",
  "architecture": "gru",
  "hidden_size": 64,
  "horizon_days": 7,
  "window_size": 60,
  "dataset": {
    "date_from": "2018-01-01",
    "date_to": "2025-12-31"
  },
  "metrics": {
    "mae": 2.8613527621145662,
    "rmse": 3.781641873128738,
    "mape": 0.02194540432030459,
    "directional_accuracy": 0.5083056478405316
  },
  "dropout": 0.0,
  "target_space": "price",
  "created_at": "2026-04-03T07:42:47.562690+00:00",
  "feature_mean": 207.75247192382812,
  "feature_std": 57.88395309448242
}
```

### Назначение `meta.json`

`meta.json` — это паспорт обучённой NN-модели. Он фиксирует:

- архитектуру;
- окно;
- горизонт;
- обучающий временной интервал;
- target space;
- train-time scaling параметры.

---

## 8.3 NN evaluate

Типовой запуск:

```bash
python -m app.pipelines.evaluate_nn \
  --artifact-dir /app/artifacts/models/GAZP/<model_version> \
  --ticker GAZP \
  --exchange moex \
  --asset-type stocks \
  --currency RUB \
  --date-from 2018-01-01 \
  --date-to 2025-12-31 \
  --horizon-days 7 \
  --out /app/artifacts/reports/nn_gazp_full_h7_gru.json
```

### Форма NN evaluation report

```json
{
  "model_version": "gazp-gru-h7-w60-hs64-2018-01-01-2025-12-31-...",
  "target_space": "price",
  "metrics": {
    "mae": 3.2780917499810234,
    "rmse": 5.6515804151046165,
    "mape": 0.01809030218564078,
    "directional_accuracy": 0.5117090184354758
  },
  "window_size": 60,
  "horizon_days": 7,
  "n_samples": 2007
}
```

### Что важно

- `evaluate_nn` требует `--artifact-dir`.
- Отчёт подтверждает, что артефакт и параметры оценки согласованы по `window_size`, `horizon_days` и `target_space`.

---

## 9. Walk-forward validation

Walk-forward в текущей реализации работает **по одной модели за запуск**.

Поддерживаемые режимы:

- `--model baseline`
- `--model nn`

### Пример baseline walk-forward

```bash
python -m app.pipelines.walk_forward \
  --ticker GAZP \
  --exchange moex \
  --asset-type stocks \
  --currency RUB \
  --date-from 2018-01-01 \
  --date-to 2025-12-31 \
  --model baseline \
  --horizon-days 7 \
  --folds 5 \
  --baseline-method moving_average \
  --ma-window 5 \
  --output /app/artifacts/reports/walk_forward_baseline_gazp_full_h7.json
```

### Пример NN walk-forward

```bash
python -m app.pipelines.walk_forward \
  --ticker GAZP \
  --exchange moex \
  --asset-type stocks \
  --currency RUB \
  --date-from 2018-01-01 \
  --date-to 2025-12-31 \
  --model nn \
  --horizon-days 7 \
  --folds 5 \
  --window-size 60 \
  --rnn-type gru \
  --hidden-size 64 \
  --dropout 0.0 \
  --max-epochs 50 \
  --batch-size 32 \
  --lr 0.001 \
  --patience 5 \
  --seed 42 \
  --output /app/artifacts/reports/walk_forward_nn_gazp_full_h7_gru.json
```

### Форма walk-forward report

```json
{
  "ticker": "GAZP",
  "date_from": "2018-01-01",
  "date_to": "2025-12-31",
  "model": "nn",
  "target_space": "price",
  "horizon_days": 7,
  "folds": 5,
  "min_train_size": 1243,
  "test_size": 166,
  "baseline_method": null,
  "ma_window": null,
  "rnn_type": "gru",
  "hidden_size": 64,
  "window_size": 60,
  "fold_metrics": [
    {
      "fold": 1,
      "train_start": 0,
      "train_end": 1243,
      "test_start": 1243,
      "test_end": 1409,
      "mae": 1.6953254276873118,
      "rmse": 2.377928017527674,
      "mape": 0.010080623322400516,
      "directional_accuracy": 0.5783132530120482
    }
  ],
  "aggregate_metrics": {
    "mae_mean": 2.4740889263842485,
    "mae_std": 0.6806451034623686,
    "rmse_mean": 3.2094346095999184,
    "rmse_std": 0.8413949144356269,
    "mape_mean": 0.01784415874765985,
    "mape_std": 0.006545627724411562,
    "directional_accuracy_mean": 0.4951807228915663,
    "directional_accuracy_std": 0.04594138786731956
  }
}
```

### Семантика walk-forward

Подтверждено фактическим запуском:

- `folds = 5`
- используется **expanding window**;
- на полном контуре `GAZP` получены:
  - `min_train_size = 1243`
  - `test_size = 166`

---

## 10. Подтверждённая конфигурация экспериментального контура (M62)

На основе кода и фактических прогонов подтверждён следующий контур формирования выборок.

### 10.1 Исследовательские временные контуры

- полный: `2018-01-01` — `2025-12-31`
- до 2022 года: `2018-01-01` — `2021-12-31`
- с 2022 года: `2022-01-01` — `2025-12-31`

### 10.2 Горизонт и окно

Подтверждено runtime-артефактами:

- `horizon_days = 7`
- `window_size = 60`

### 10.3 Holdout

Для baseline holdout подтверждён split:

- train `70%`
- val `15%`
- test `15%`

### 10.4 NN supervised samples

В основном NN pipeline:

1. из исходного ряда close-цен строятся supervised windows;
2. затем готовые окна хронологически делятся на train/validation части.

Это означает, что для описания текущей NN-ветки корректнее писать:

> из временного ряда цен закрытия формируются оконные supervised-примеры, после чего они хронологически разделяются на обучающую и валидационную части.

### 10.5 Walk-forward

Walk-forward используется как более строгая временная проверка поверх основного holdout-контура.

---

## 11. Артефакты и файловая структура

Типовые директории:

```text
artifacts/
  models/
    <TICKER>/<model_version>/
      model.pt
      meta.json
  reports/
    baseline_<...>.json
    nn_<...>.json
    walk_forward_baseline_<...>.json
    walk_forward_nn_<...>.json
  tables/
  figures/
```

### Практически подтверждённые файлы

- `artifacts/reports/baseline_gazp_full_h7.json`
- `artifacts/reports/baseline_gazp_pre2022_h7.json`
- `artifacts/reports/baseline_gazp_post2022_h7.json`
- `artifacts/reports/nn_gazp_full_h7_gru.json`
- `artifacts/reports/walk_forward_baseline_gazp_full_h7.json`
- `artifacts/reports/walk_forward_nn_gazp_full_h7_gru.json`
- `artifacts/models/GAZP/<model_version>/meta.json`

---

## 12. Ограничения и замечания по текущей реализации

### 12.1 LSTM

Код поддерживает `lstm`, но в подтверждённом runtime-контуре текущего отчёта фактически прогонялась `gru`.

### 12.2 Public API vs альтернативные схемы

В репозитории есть несогласованность между частью схем и фактически подключённым роутером. При документировании и интеграции нужно опираться на **реально зарегистрированный** endpoint `/api/v1/predict` из `app.api_v1.predict`.

### 12.3 Walk-forward orchestration

Текущий `walk_forward.py` сохраняет **отдельный отчёт на одну модель за запуск**, например:

- `walk_forward_baseline_<...>.json`
- `walk_forward_nn_<...>.json`

Поэтому downstream-логика, ожидающая один unified report сразу для baseline и nn, должна проверяться отдельно.

---

## 13. Локальная разработка и тесты

### Установка зависимостей

```bash
pip install -r requirements.txt -r requirements-dev.txt
```

### Локальный запуск API

```bash
export MARKETDATA_BASE_URL="http://marketdata:8002"
uvicorn app.main:app --host 0.0.0.0 --port 18001 --log-level info
```

### Запуск тестов

```bash
pytest -q
```

---

## 14. Роль сервиса в архитектуре FINLAB

```text
MarketData  --->  ML Service  --->  Engine
     |                |
   candles         forecasts / artifacts
```

### MarketData

- хранение и отдача исторических данных;
- read API свечей;
- при необходимости ingest API прогнозов.

### ML Service

- baseline и NN модели;
- offline experiments;
- NN artifacts;
- direct evaluation;
- walk-forward validation;
- inference API по входному ряду `closes`.

### Engine

- стратегии;
- торговая логика;
- portfolio analytics;
- backtesting.

ML Service не должен дублировать функциональность Engine.
