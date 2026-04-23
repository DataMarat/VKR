# FINLAB ML — Baseline: How-to (контейнер `ml`)

Ниже — практический сценарий проверки baseline-контура ML‑сервиса **изнутри контейнера**.

Покрывает:

- где находится код внутри контейнера  
- как запускать CLI (`pipelines.evaluate`, `pipelines.train`, `pipelines.walk_forward`)  
- где искать артефакты (`report.json`)  
- как проверять воспроизводимость  
- как отлаживать типовые ошибки  

---

## 0) Предпосылки

- Стек поднят через Docker Compose  
- Контейнер `ml` запущен  
- Код внутри контейнера находится в каталоге `/app`  

Быстрая проверка:

```bash
docker compose ps
docker compose logs -n 50 ml
```

---

## 1) Зайти в контейнер `ml`

**Вариант A:**

```bash
docker compose exec ml /bin/bash
```

**Вариант B:**

```bash
docker compose exec ml sh
```

---

## 2) Проверить структуру проекта внутри контейнера

```bash
pwd
ls -la
```

Перейти в каталог приложения:

```bash
cd /app
ls -la
```

Python‑пакет:

```bash
ls -la /app/app
```

Запуск CLI выполняется через:

```bash
python -m app.<module>
```

Это важно, чтобы Python корректно видел пакет `app`.

---

## 3) Проверить наличие CLI pipelines

```bash
find /app/app/pipelines -maxdepth 1 -type f -name "*.py" -print
```

Ожидается:

- `/app/app/pipelines/__init__.py`
- `/app/app/pipelines/evaluate.py`
- `/app/app/pipelines/train.py`
- `/app/app/pipelines/walk_forward.py`

---

## 4) Запуск `evaluate` (проверка baseline-контура)

Что делает команда:

- выполняет time‑split (`train / val / test`)  
- строит baseline прогноз  
- рассчитывает метрики на test‑выборке  
- сохраняет JSON‑отчёт  

Команда:

```bash
cd /app

python -m app.pipelines.evaluate   --ticker SBER   --exchange moex   --asset-type stocks   --currency RUB   --date-from 2018-01-01   --date-to 2026-02-23   --horizon-days 5   --baseline-method moving_average   --ma-window 10   --seed 42   --out /app/artifacts/reports/sber_ma10_h5.json
```

Ожидаемый результат:

```
[OK] wrote /app/artifacts/reports/sber_ma10_h5.json
```

---

## 5) Проверить создание артефакта

```bash
ls -la /app/artifacts
ls -la /app/artifacts/reports
```

Посмотреть содержимое:

```bash
cat /app/artifacts/reports/sber_ma10_h5.json | head -n 200
```

Отчёт содержит:

- `run_id`
- `created_at`
- `asset.{exchange, asset_type, ticker, currency}`
- `dataset.split.{train_ratio, val_ratio, test_ratio}`
- `model.{kind, method, params, version}`
- `metrics.{mae, rmse, mape, directional_accuracy}`
- `notes.{mape_policy, directional_accuracy_def}`

---

## 6) Проверка воспроизводимости

Повторный запуск с теми же параметрами и `seed` должен давать одинаковые метрики.

```bash
cd /app

python -m app.pipelines.evaluate --ticker SBER --exchange moex --asset-type stocks --currency RUB --date-from 2018-01-01 --date-to 2026-02-23 --horizon-days 5 --baseline-method moving_average --ma-window 10 --seed 42 --out /tmp/r1.json

python -m app.pipelines.evaluate --ticker SBER --exchange moex --asset-type stocks --currency RUB --date-from 2018-01-01 --date-to 2026-02-23 --horizon-days 5 --baseline-method moving_average --ma-window 10 --seed 42 --out /tmp/r2.json
```

Сравнить метрики:

```bash
python - <<'PY'
import json
r1=json.load(open("/tmp/r1.json","r",encoding="utf-8"))
r2=json.load(open("/tmp/r2.json","r",encoding="utf-8"))
print("metrics_equal:", r1["metrics"]==r2["metrics"])
print("metrics:", r1["metrics"])
PY
```

Ожидаемо:

```
metrics_equal: True
```

Поля времени (`created_at`) могут отличаться — это нормально.

---

## 7) Запуск `train` (точка управления экспериментом)

Команда запуска эксперимента:

```bash
cd /app

python -m app.pipelines.train   --ticker SBER   --exchange moex   --asset-type stocks   --currency RUB   --date-from 2018-01-01   --date-to 2026-02-23   --horizon-days 5   --baseline-method moving_average   --ma-window 10   --seed 42   --out-dir /app/artifacts/runs/sber_ma10_h5
```

Проверка:

```bash
ls -la /app/artifacts/runs/sber_ma10_h5

cat /app/artifacts/runs/sber_ma10_h5/config.json | head -n 120
cat /app/artifacts/runs/sber_ma10_h5/report.json | head -n 200
```

---

## 8) Walk‑forward оценка

```bash
python -m app.pipelines.walk_forward   --ticker SBER   --date-from 2020-01-01   --date-to 2020-12-31   --model baseline   --horizon-days 7   --folds 5
```

Эта команда:

- выполняет последовательную оценку модели по временным фолдам  
- агрегирует метрики по каждому фолду  

---

## 9) Проверка baseline через API `/api/v1/predict`

Запускать **с хоста**, не из контейнера:

```bash
curl -sS -X POST "http://localhost:${ML_PORT:-18001}/api/v1/predict"   -H "Content-Type: application/json"   -d '{
    "date_from":"2026-02-01",
    "horizon_days":5,
    "asset":{"asset_type":"stocks","exchange":"MOEX","asset_name":"SBER","currency":"RUB"},
    "model":"baseline"
  }'
```

Посмотреть логи:

```bash
docker compose logs -f ml
```

---

## 10) Типовые проблемы

### `ModuleNotFoundError: No module named 'app'`

Причина:  
CLI запускается не из каталога `/app`.

Решение:

```bash
cd /app
python -m app.pipelines.evaluate
```

---

### `TypeError: 'coroutine' object is not iterable`

Причина:  
асинхронная функция вызывается как синхронная.

Решение:  
использовать `await` или `asyncio.run()` внутри CLI.

---

### `{"detail":"insufficient data"}`

Причины:

- запрос в будущее  
- неправильный регистр `exchange` (`MOEX` vs `moex`)  
- недостаточно свечей для `horizon`  

Проверка данных:

```bash
curl -sS "http://marketdata:8002/api/v1/candles/1d/SBER?asset_type=stocks&exchange=moex&currency=RUB&order=desc&limit=5&format=objects"
```

---

## 11) Выход из контейнера

```bash
exit
```
