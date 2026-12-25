# Протокол стендовых измерений задержек (TD-7)

Документ закрывает TD-7 «Реальная серверная диагностика и стендовые измерения»:
фиксирует методику, схему стенда, воспроизводимые команды, пороги приёмки и
формат отчётов. Измерения выполняет `tools/bench_latency.py` (только стандартная
библиотека Python 3; `pyserial` нужен лишь для явно запрошенных live-режимов).

Пороги взяты из `docs/SITE_COVERAGE_MATRIX.md` и `README.md`:

| Канал / контур | Обещание | Порог приёмки в harness |
|---|---|---|
| ESP-NOW между бортами | `< 3 мс/хоп`, multi-hop до 16 хопов (`SWARM_RELAY_DEFAULT_TTL=16`) | `max_ms < 3.0` на каждом хопе |
| Видео «камера → сервер → оператор» | `30–60 мс`, `≤ 60 мс` | `p95_ms ≤ 60.0` по `drones[].video_latency_ms` |
| Управление / телеметрия | сервер 30–60 Гц, телеметрия 50 Гц, контур `30–60 мс` | RTT `p95_ms ≤ 60.0`, jitter `p95_ms ≤ 15.0`, потери `≤ 1%` |
| RS-485 «Периметр» / радар | до 300 м, `MagUnifiedPacket` / `Radar*` | turnaround `p95_ms ≤ 5.0`, error rate `≤ 0.1%`; 300 м — только field-приёмка |

## 1. Общие правила

Запуск из корня репозитория интерпретатором виртуального окружения:

```bash
.venv/bin/python tools/bench_latency.py --help
.venv/bin/python tools/bench_latency.py <video|control|espnow_hop|rs485> --help
```

Общие опции отчётов есть у каждой подкоманды:

```bash
--json reports/video.json     # записать JSON-отчёт
--csv  reports/video.csv      # записать CSV-отчёт
--json -                      # JSON в stdout (человеческая таблица уходит в stderr)
--quiet                       # не печатать человеческую таблицу
```

Коды выхода:

* `0` — порог пройден;
* `1` — порог нарушен (`passed=false`, причина в `failures`);
* `2` — ошибка данных/IO: нет выборки, таймаут HTTP/UDP, нет файла лога,
  отсутствует `pyserial` в live-режиме и т.п.

Статистика считается детерминированно: `min`, `median`, `mean`, `max`,
`stdev` (популяционное), `p95` — **nearest-rank** (без интерполяции).
Jitter — абсолютные разности соседних успешных RTT; для него считаются те же
статистики. Все dry-run режимы используют фиксированный `--seed`, поэтому
отчёты воспроизводимы побайтно (кроме `generated_at`).

Отчёты — артефакты запуска; в репозиторий их коммитить не обязательно.
Каталог для `--json/--csv` создаётся автоматически.

## 2. `video` — задержка видеопотока по `/api/state`

### Что измеряется

Сервер (`server/main.py`, `FrameProcessor._track_latency`) оценивает задержку
«захват кадра CAM → отображение у сервера» по 16-битной метке `millis()` CAM в
`VideoChunkHeader.reserved`, вычитая минимальное смещение часов за окно ~25 с и
ограничивая значение `0…60 с`. `WebConsole.build_state` добавляет это значение
как `drones[].video_latency_ms` (округлённое до мс). Harness опрашивает
`GET /api/state` и собирает все значения `video_latency_ms` по всем бортам.

### Стенд и подготовка

1. Поднять сервер (уже запущенный на `127.0.0.1:8080` можно использовать
   только на чтение; не перезапускать в рамках бенчмарка).
2. Убедиться, что хотя бы один CAM подключён и шлёт видео: в `/api/state` у
   дрона `has_frame=true`, `video_fps > 0`.
3. Желательно дать серверу 25–30 с работы, чтобы окно `_track_latency`
   заполнилось и постоянное смещение часов CAM устоялось.

### Команды

```bash
# 30 опросов с шагом 0.2 с, порог p95 <= 60 мс, JSON + CSV
.venv/bin/python tools/bench_latency.py video \
  --url http://127.0.0.1:8080 --samples 30 --interval 0.2 \
  --threshold 60 --min-samples 10 \
  --json reports/video.json --csv reports/video.csv
```

Проверка обработки отсутствия данных (должна вернуть код 2, не падать):

```bash
.venv/bin/python tools/bench_latency.py video \
  --url http://127.0.0.1:9 --samples 2 --timeout 0.2 --interval 0
```

### Критерий и оговорки

* Приёмка: `p95_ms ≤ 60.0` и `count ≥ --min-samples`.
* Отдельные таймауты/HTTP-ошибки не роняют прогон, если выборка набрана; при
  нуле выборки — код 2.
* `video_latency_ms` — серверная оценка; она не включает задержку отрисовки
  браузера/оператора и сеть за пределами сервера. Значение ограничено
  сервером сверху (`max(0, min(60, latency))`), поэтому «упирание» в 60 мс —
  сигнал деградации, а не точное измерение.
* В `details.by_drone` статистика ведётся по каждому борту; `details.api_rtt`
  показывает время самого HTTP-запроса `/api/state` (накладные расходы опроса).

## 3. `control` — roundtrip управления/телеметрии

### Что измеряется

* `--mode loopback` — реальный UDP-обмен на `127.0.0.1` (эфемерный порт):
  клиент отправляет `ControlPacket` (24 Б + 16 Б HMAC-SHA256 через
  `shared/protocol.py`), встроенный эхо-сервер проверяет CRC/подпись и отвечает
  `TelemetryPacket` (86 Б, CRC16); клиент проверяет `valid()` и совпадение `seq`,
  измеряет RTT `perf_counter_ns()`. Это проверяет сериализацию/парсинг реальных
  пакетов SWARM и UDP-стек хоста без железа и без запуска сервера на портах
  5600–5602.
* `--mode dry-run` — детерминированная синтетическая модель RTT
  (`--base-ms`, `--jitter-ms`, `--seed`); не открывает сеть и пригодна для CI.

### Команды

```bash
# Детерминированный self-test без сети
.venv/bin/python tools/bench_latency.py control --mode dry-run \
  --samples 200 --base-ms 2.0 --jitter-ms 0.5 --seed 1 \
  --threshold 60 --jitter-threshold 15 --max-loss-rate 0.01 \
  --json reports/control_dry.json

# Реальный UDP loopback с пакетами протокола SWARM
.venv/bin/python tools/bench_latency.py control --mode loopback \
  --samples 200 --interval 0 --timeout 0.5 \
  --json reports/control_loopback.json --csv reports/control_loopback.csv

# Демонстрация отказа порога (код 1)
.venv/bin/python tools/bench_latency.py control --mode dry-run \
  --samples 50 --threshold 1.0 --quiet; echo $?
```

### Критерий и оговорки

* Приёмка: `RTT p95 ≤ --threshold` (60 мс), `jitter p95 ≤ --jitter-threshold`
  (15 мс), `loss_rate ≤ --max-loss-rate` (1%).
* Loopback измеряет только хост-стек и сериализацию пакетов; он **не**
  включает Wi-Fi/ESP-NOW/UART. Для сквозного LAN/SITL замера запускайте
  loopback/SITL на том же хосте с реальным сетевым контуром и учитывайте, что
  RTT «сервер → борт → сервер» включает радиоэфир.
* На портах 5600–5602 сервер не требуется; harness не конфликтует с уже
  запущенным сервером на 8080.

## 4. `espnow_hop` — задержка ESP-NOW на хоп

### Что измеряется

* `--simulate` (по умолчанию без `--log`/`--live`) — детерминированная
  генерация 3-хоповой цепочки: `--messages` сообщений × `--hops` хопов,
  задержка хопа = `base_ms ± jitter_ms` (`--seed`). Проверяет математику,
  пороги и отчётность harness, но не радио.
* `--log PATH` — разбор лога последовательного порта/захвата (можно `-` для
  stdin). Ожидаются строки с парами `key=value`; минимально:
  `msg=<id>` (или `msg_id`), `hop=<0..N>`, временная метка (`ts_us`, `ts_ms`,
  `ts_s` или `ts`/`t`, единица для голых ключей задаётся `--log-ts-unit`).
  `hop=0` — момент TX у источника, `hop=k` — приём k-м ретранслятором;
  задержка хопа `k = ts(k) − ts(k−1)`. Необязательный `origin=<id>` разделяет
  одинаковые `msg` разных отправителей.
* `--live --port PORT [--baud 115200 --duration 5]` — явный live-режим чтения
  serial-порта; без флага `--live` порт не открывается (передача `--port` без
  `--live` — ошибка аргументов). Нужен `pyserial`.

Канонический формат строки (пример для 3 хопов):

```text
[ESPNOW] msg=42 origin=1 hop=0 relay=1 ts_us=1000000
[ESPNOW] msg=42 origin=1 hop=1 relay=2 ts_us=1000400
[ESPNOW] msg=42 origin=1 hop=2 relay=3 ts_us=1000900
[ESPNOW] msg=42 origin=1 hop=3 relay=4 ts_us=1001500
```

### Команды

```bash
# Синтетическая 3-хоповая цепочка (40 сообщений на хоп, seed=7)
.venv/bin/python tools/bench_latency.py espnow_hop --simulate \
  --messages 40 --hops 3 --seed 7 --threshold 3.0 \
  --json reports/espnow_3hop.json --csv reports/espnow_3hop.csv

# Разбор реального лога (пример формата — в docs или из захвата)
.venv/bin/python tools/bench_latency.py espnow_hop \
  --log reports/espnow_serial.log --log-ts-unit us --threshold 3.0

# Явный live-захват с serial-порта (gated behind --live; нужен pyserial)
.venv/bin/python tools/bench_latency.py espnow_hop --live \
  --port /dev/cu.usbserial-XXXX --baud 115200 --duration 5 \
  --log-ts-unit us --json reports/espnow_live.json
```

### Критерий и оговорки

* Приёмка: на **каждом** хопе `max_ms < 3.0` (строгое `<`, как в обещании
  «< 3 мс/хоп»); пропуск хопа в цепочке — ошибка. Статистика по хопам и
  общая выводятся в таблице, `stats` — общая, `details.hops[]` — по хопам.
* `millis()` ESP32 имеет разрешение 1 мс — этого недостаточно для
  доказательства `<3 мс/хоп`. Для live-измерения нужны `micros()`/метки
  внешнего логического анализатора; USB-serial добавляет собственную буферизацию
  и джиттер.
* Текущая прошивка CAM не печатает per-hop метки ретрансляции по умолчанию;
  для live-режима требуется инструментированный захват (или внешние метки
  времени), формирующий строки канонического формата. Synthetic-режим не
  является стендовым доказательством радио.
* 16 хопов соответствуют `SWARM_RELAY_DEFAULT_TTL=16` (`shared/protocol.h`).

## 5. `rs485` — линия «Периметр» / радар

### Что измеряется

* Без `--port` (или с `--dry-run`) — детерминированная модель turnaround:
  кадр `AA 55 | 0x09 | len(2 LE) | MagUnified 36 Б | CRC16(2 LE)` = 43 Б;
  время на проводе `43 × 10 / baud` (при 921600 бод ≈ 0.466 мс), модель
  `2 × wire_time + 0.2 мс` + `--jitter-ms`; `--sim-errors` позволяет проверить
  ветку ошибок.
* С `--port PORT` — реальный эхо-тест: harness открывает serial-порт (только
  по явному флагу), шлёт 43-байтовый кадр, ждёт точный эхо-ответ, измеряет
  turnaround и считает долю ошибок/таймаутов. Нужен `pyserial`.

### Команды

```bash
# Dry-run (CI / без железа), с явным указанием, что 300 м не подтверждены
.venv/bin/python tools/bench_latency.py rs485 --dry-run \
  --samples 100 --baud 921600 --threshold 5.0 --max-error-rate 0.001 \
  --json reports/rs485_dry.json --csv reports/rs485_dry.csv

# Проверка ветки ошибок (должен вернуть код 1)
.venv/bin/python tools/bench_latency.py rs485 --dry-run \
  --samples 100 --sim-errors 5 --max-error-rate 0.001 --quiet; echo $?

# Эхо-тест на стенде через USB-RS485 адаптер (явный порт, нужен pyserial)
.venv/bin/python tools/bench_latency.py rs485 \
  --port /dev/cu.usbserial-XXXX --baud 921600 --samples 1000 \
  --timeout 0.2 --json reports/rs485_live.json
```

### Приёмка 300 м (полевой тест)

Dry-run и CI **не** подтверждают 300 м. Если указан
`--field-length-m 300` без `--field-verified`, harness возвращает FAIL.
Флаг `--field-verified` — подтверждение оператора, что выполнены физические
проверки:

1. Витая пара A/B + GND; **120 Ом** на обоих концах линии; fail-safe bias на
   главном посту: 560 Ом A→3,3 В, 560 Ом B→GND.
2. Трансиверы SP3485/MAX3485 (3,3 В) или изолированные ADM2582E/ADM2483;
   TVS SM712 и синфазный дроссель у разъёма.
3. При ошибках/маргинальном сигнале на 300 м — установить RS-485 повторитель
   (repeater) в середине линии и проверить сегменты по 150 м.
4. Снять не менее 1000 кадров на 300 м: `error_rate ≤ 0.1%`, turnaround
   `p95 ≤ 5 мс`.

```bash
# Запускать только после реального полевого теста на 300 м
.venv/bin/python tools/bench_latency.py rs485 \
  --port /dev/cu.usbserial-XXXX --baud 921600 --samples 1000 \
  --field-length-m 300 --field-verified \
  --json reports/rs485_300m.json --csv reports/rs485_300m.csv
```

### Критерий и оговорки

* Приёмка: `turnaround p95 ≤ 5.0 мс`, `error_rate ≤ 0.001`, при
  `--field-length-m >= 300` обязателен `--field-verified`.
* Dry-run не открывает порт и проверяет только harness/модель; live-режим
  зависит от USB-RS485 адаптера (его задержка не входит в целевую линию).
* Отдельно проверяйте, что эхо возвращает именно отправленный кадр (CRC и
  содержимое), а не шум.

## 6. Схема отчёта

### JSON (`schema = "swarm.bench_latency.v1"`)

```json
{
  "schema": "swarm.bench_latency.v1",
  "mode": "video | control | espnow_hop | rs485",
  "generated_at": "2026-01-01T00:00:00+00:00",
  "passed": true,
  "failures": [],
  "threshold": {"metric": "p95_ms", "limit": 60.0, "comparison": "<="},
  "params": {"..." : "параметры запуска"},
  "stats": {
    "count": 30, "min_ms": 12.0, "median_ms": 28.0, "mean_ms": 29.1,
    "p95_ms": 44.0, "max_ms": 51.0, "stdev_ms": 9.3
  },
  "details": {
    "video": "url, polls_ok, http_errors, drones_seen, active_frame_polls, api_rtt, by_drone",
    "control": "mode, jitter{...}, losses, total, loss_rate, max_loss_rate, protocol",
    "espnow_hop": "source, hop_count, hops[{hop, stats, passed}], samples_per_hop, parse",
    "rs485": "mode, baud, frame_bytes, wire_ms_per_frame, samples, successes, errors, error_rate, max_error_rate, field_acceptance{...}"
  },
  "caveats": ["оговорки режима"]
}
```

Для `espnow_hop` верхнеуровневый `stats` — общая статистика по всем хопам,
`details.hops[]` — по каждому хопу. Для ошибки данных (`exit 2`) добавляется
верхнеуровневое поле `"error"` и `passed=false`.

### CSV

Заголовок фиксирован:

```text
schema,mode,scope,count,min_ms,median_ms,mean_ms,p95_ms,max_ms,stdev_ms,threshold_ms,error_rate,max_error_rate,passed,note
```

`scope`: `video` / `control_roundtrip` / `rs485_echo` / `hop1..hopN` + `overall`
(для `espnow_hop`) / имя режима для строки ошибки. `passed` — `true`/`false`,
`error_rate`/`max_error_rate` заполняются для `rs485`.

## 7. Ограничения и что не покрывается

* В CI/без железа доступны только `video` (нужен запущенный сервер с
  видео), `control` (loopback/dry-run), `espnow_hop --simulate`,
  `espnow_hop --log` (при наличии лога), `rs485 --dry-run`. Реальные
  radio/RS-485/камера измерения требуют стенда; отчёт обязан явно помечать
  синтетические данные (`details.synthetic`/`source`).
* `video_latency_ms` — серверная оценка, ограниченная сверху 60 с, с
  разрешением 1 мс; источник — метка CAM `millis()`.
* ESP-NOW: 1 мс разрешение `millis()` недостаточно для порога 3 мс; live-лог
  должен формироваться с `micros()`/внешними метками. Прошивка по умолчанию не
  логирует per-hop timestamp.
* RS-485: 300 м — обязательный полевой тест с терминаторами, bias,
  защитой и, при необходимости, повторителем; harness проверяет только
  электрическую/протокольную часть на доступной длине.
* `control --mode loopback` не измеряет Wi-Fi/ESP-NOW; для сквозной оценки
  используйте стенд/SITL с реальным сетевым контуром и теми же порогами.
