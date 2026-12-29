# tools/

Вспомогательные утилиты сопровождения проекта. Запускать из корня репозитория
(или из `tools/`, если не указано иное); для симулятора нужен `.venv`, созданный
по инструкции из `sim/README.md`.

| Инструмент | Назначение | Пример |
|---|---|---|
| `install_macos.sh` | Установка зависимостей симулятора на macOS (OpenCV + сборка PyBullet из sdist с обходом `fdopen`). | `PYTHON=.venv/bin/python bash tools/install_macos.sh` |
| `kaggle/SWARM_Kaggle_Training.ipynb` | Готовый Kaggle Notebook (headless Linux): клонирование репозитория, опциональное наложение снимка текущего кода из Dataset `swarm-current-code` и восстановление чекпоинтов из `swarm-trained-artifacts`, установка `sim/requirements-kaggle.txt`, патч многопроцессных CEM-роллаутов (`train_all_cycle.py --workers`), обучение зрения/CNN и политик, int8-экспорт с `--verify` и упаковка `swarm_trained_artifacts.zip`. | Открыть в Kaggle (Internet ON; accelerator TPU VM 96 vCPU или GPU T4 x2) |
| `kaggle/parallel_rollouts.patch` | Дифф патча `--workers` для `sim/train_all_cycle.py` (применяется ноутбуком, если склонирована старая ревизия). | `git apply tools/kaggle/parallel_rollouts.patch` |
| `export_to_firmware.py` | Экспорт обученных CEM-политик и настроек роя из `sim/models/` в заголовки прошивки + хостовая верификация (`--verify`). | `python3 tools/export_to_firmware.py --list` |
| `export_cnn_to_firmware.py` | Экспорт обученной CNN в int8-заголовок прошивки CAM + хост-сверка int8 C++/float numpy: `--kind flag` — white-flag CNN из `sim/models/white_flag_cnn.npz` в `firmware/cam/include/edge_cnn_data.h`; `--kind weapon` — CNN силуэта оружия из `sim/models/weapon_cnn.npz` в `firmware/cam/include/weapon_cnn_data.h`. | `python3 tools/export_cnn_to_firmware.py` / `python3 tools/export_cnn_to_firmware.py --kind weapon` |
| `capture_screenshots.py` | Рендер галереи скриншотов всех процедурных сцен (top/third/fpv + contact sheets). | `python3 tools/capture_screenshots.py --size 1280x720` |
| `room_breach_video.py` | Сценарий «вторжение в охраняемое помещение»: 30 с тишины, падение дверей на 31-й с, 3 манекена; 4 отдельных видео (вид сверху + 3 POV) и контакт-лист, 1:1 скорость. | `python3 tools/room_breach_video.py --quiet 30 --breach 31 --duration 40` |
| `swarm_battle_real.py` | Тот же боевой сценарий на **реальном** симуляторе: PyBullet-сцена `apartment` (4 комнаты + коридор), `VirtualDrone` (динамика, ToF, таран, питарда), настоящие манекены `TrainingScenario`, живая матка-центр управления (`guide_drone`), которую выстрелом уничтожает диверсант → рой переходит на dead-hand (`SwarmMind`). 7 отдельных видео (вид сверху, 2 ракурса, 4 POV) + контакт-лист, 1:1 скорость; `--no-render` — быстрая проверка без записи. | `python3 tools/swarm_battle_real.py --fps 20 --panel 480x270` |
| `swarm_battle_video.py` | Большое здание с комнатами: вход врагов на 3-й с, убегающий хозяин, стрелок + фланкер + бегун, дроны (тараны/пиро/электрошок), матка роя в дальней комнате уничтожается выстрелом; 7 видео + контакт-лист, 1:1 скорость. | `python3 tools/swarm_battle_video.py --fps 15 --panel 480x270` |
| `flash_cam_ota.sh` | Сборка и обновление прошивки ESP32-CAM по Wi-Fi через ArduinoOTA (`espota`, порт 3232, пароль из `CAM_OTA_PASSWORD`/`CAM_AUTH_KEY`). На время загрузки кратковременно останавливает локальный сервер, чтобы CAM прекратил видео; делает до 3 попыток. Нужна после первой прошивки CAM по UART с OTA-сборкой (`min_spiffs.csv`). | `bash tools/flash_cam_ota.sh 192.168.0.188` |
| `bench_latency.py` | Воспроизводимый harness стендовых измерений TD-7: `video` (`/api/state` `video_latency_ms`, p95 ≤ 60 мс), `control` (UDP loopback/dry-run RTT+jitter), `espnow_hop` (лог/синтетика 3 хопа, <3 мс/хоп), `rs485` (dry-run/эхо, field-приёмка 300 м); JSON/CSV отчёты, ненулевой код при нарушении порога. Протокол — `docs/BENCHMARK_PROTOCOL.md`. | `.venv/bin/python tools/bench_latency.py control --mode loopback --json out.json` |
| `test_damaged_flight.py` | Host-тесты повреждённого полёта: один/два отказа моторов, COM shift, safe RTB/hold, ground at 3 моторах. | `.venv/bin/python -m unittest tests.test_damaged_flight -v` |
| `test_acoustic_swarm.py` | Host-тесты безопасной акустической связи и echo-ranging с round-trip/TTL/SNR guard. | `.venv/bin/python -m unittest tests.test_acoustic_swarm -v` |
| `payload_fiber/` | Два варианта сменной fiber-payload нагрузки: budget ESP32-CAM/S3 и high-end CanMV K230/OV9281/InGaAs. HMAC pairing, track/HALT protocol, 1.2 мс UART, host-модель. | `pio run -d firmware/payload_fiber -e esp32s3-fiber-budget` |

По умолчанию `capture_screenshots.py` пишет в `sim/screenshots`, а
`export_to_firmware.py` читает `sim/models` и обновляет
`firmware/fc/src/trained_policy_data.h` и
`firmware/cam/include/swarm_tuned_params.h`.
