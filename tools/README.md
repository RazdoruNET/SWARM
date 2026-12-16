# tools/

Вспомогательные утилиты сопровождения проекта. Запускать из корня репозитория
(или из `tools/`, если не указано иное); для симулятора нужен `.venv`, созданный
по инструкции из `sim/README.md`.

| Инструмент | Назначение | Пример |
|---|---|---|
| `install_macos.sh` | Установка зависимостей симулятора на macOS (OpenCV + сборка PyBullet из sdist с обходом `fdopen`). | `PYTHON=.venv/bin/python bash tools/install_macos.sh` |
| `export_to_firmware.py` | Экспорт обученных CEM-политик и настроек роя из `sim/models/` в заголовки прошивки + хостовая верификация (`--verify`). | `python3 tools/export_to_firmware.py --list` |
| `export_cnn_to_firmware.py` | Экспорт обученной white-flag CNN из `sim/models/white_flag_cnn.npz` в `firmware/cam/include/edge_cnn_data.h` + хост-сверка C++/numpy. | `python3 tools/export_cnn_to_firmware.py` |
| `capture_screenshots.py` | Рендер галереи скриншотов всех процедурных сцен (top/third/fpv + contact sheets). | `python3 tools/capture_screenshots.py --size 1280x720` |

По умолчанию `capture_screenshots.py` пишет в `sim/screenshots`, а
`export_to_firmware.py` читает `sim/models` и обновляет
`firmware/fc/src/trained_policy_data.h` и
`firmware/cam/include/swarm_tuned_params.h`.
