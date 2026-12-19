# Док-навигация и возврат на зарядку (TD-5)

Документ описывает реализацию P0/TD-5 «Возврат на зарядку»: протокол
`DockNavPacket`, модуль FC `dock_nav`, состояния возврата/зарядки, SITL и
ограничения по реальному железу. Политика `RETURN_TO_CHARGE` остаётся
политикой по умолчанию; операторский override `LAST_PASS` сохраняется.

## 1. Протокол (`shared/protocol.h`, `shared/protocol.py`)

Новый пакет **`DockNavPacket`** — 34 байта, little-endian, packed, magic
`SWARM_MAGIC_DOCK_NAV = 0x5357444E` (`"SWDN"`), версия `SWARM_VERSION`,
CRC16-CCITT по первым 32 байтам (смещение `crc16 = 32`). UART-тип для
передачи CAM/док-линком в FC: `SWARM_UART_TYPE_DOCK_NAV = 0x0F`.

| Смещение | Размер | Поле | Описание |
|---:|---:|---|---|
| 0 | 4 | `magic` | `0x5357444E` |
| 4 | 1 | `version` | `1` |
| 5 | 1 | `drone_id` | `0xFF` = broadcast |
| 6 | 1 | `flags` | `SWARM_DOCK_NAV_FLAG_*` |
| 7 | 1 | `dock_id` | идентификатор площадки/маяка |
| 8 | 2 | `seq` | счётчик пакетов |
| 10 | 4 | `timestamp_ms` | метка времени |
| 14 | 2 | `x_cm` | центр дока относительно точки старта, +x вперёд |
| 16 | 2 | `y_cm` | +y влево |
| 18 | 2 | `z_cm` | +z вверх (поверхность площадки обычно 0) |
| 20 | 2 | `beacon_bearing_cdeg` | пеленг на док (heading drone→dock), сантиградусы, знак как у `yaw_deg` (clockwise positive) |
| 22 | 2 | `beacon_range_cm` | горизонтальная дальность, `0xFFFF` = неизвестно |
| 24 | 2 | `beacon_rssi_dbm` | уровень сигнала маяка |
| 26 | 2 | `pad_radius_cm` | радиус посадочной зоны (0 = default 35 см) |
| 28 | 2 | `charge_voltage_mv` | напряжение на доке/заряднике |
| 30 | 2 | `charge_current_ma` | ток зарядки, + при заряде |
| 32 | 2 | `crc16` | CRC16-CCITT |

Флаги `flags`:

* `SWARM_DOCK_NAV_FLAG_VALID (0x01)` — поля пакета корректны;
* `SWARM_DOCK_NAV_FLAG_COORDS_VALID (0x02)` — `x_cm/y_cm/z_cm` пригодны;
* `SWARM_DOCK_NAV_FLAG_BEACON_VALID (0x04)` — `beacon_bearing_cdeg` и
  `beacon_range_cm` пригодны;
* `SWARM_DOCK_NAV_FLAG_LANDED (0x08)` — борт на площадке;
* `SWARM_DOCK_NAV_FLAG_CHARGING (0x10)` — зарядка идёт;
* `SWARM_DOCK_NAV_FLAG_FULL (0x20)` — заряд завершён / батарея полна.

Добавлено состояние телеметрии `SWARM_STATE_CHARGING = 9` (борт сел на док,
обезоружен, идёт зарядка). Существующие размеры и значения состояний не
менялись, поэтому протокол обратно совместим.

## 2. Аппаратная часть: маяк/площадка и хуки

Реализован чистый интерфейс для бортового оборудования:

* **`DockNavPacket`** может приходить в FC по UART (`0x0F`) или быть
  инжектирован для HIL/стенда через `fcInjectDockNav(&pkt)`.
* **Маяк/координаты.** Для наведения FC нужен либо свежий пакет с флагом
  `BEACON_VALID` (пеленг + дальность), либо `COORDS_VALID` вместе с
  `DockNav::PoseProviderFn` — хуком локальной горизонтальной позиции
  относительно точки старта (оптический поток, UWB, триангуляция по маякам).
  Если хук не задан, координаты используются только как справочные.
* **Датчик зарядки.** `DockNav::ChargeSenseFn` возвращает свежие
  `voltage_mv`/`current_ma` (например, INA219/ADC зарядного модуля).
  Без датчика зарядка определяется по:
  1) флагам/полю `charge_current_ma` в свежем `DockNavPacket`;
  2) fallback-росту напряжения батареи относительно напряжения в момент
     посадки (`DOCK_NAV_CHARGE_RISE_MV = 30 мВ` не раньше чем через 1 с).

Площадка по умолчанию: точка старта (`home_pos`) с радиусом 35 см. Для
реальной площадки координаты/радиус передаются в `DockNavPacket`.

## 3. Логика FC (`firmware/fc/src/dock_nav.h/.cpp` + `main.cpp`)

Модуль `DockNav` не зависит от Arduino/FreeRTOS и покрыт host-тестом
(компиляция `g++` в `tests/test_dock_nav.py`).

Фазы:

1. **`HOMING`** — наведение на док:
   * по маяку: пеленг → скорость разворота (до 60 °/с), при рассогласовании
     < 20° — наклон вперёд на 8°; удержание высоты `450 мм` по нижнему ToF;
     препятствие впереди < 450 мм притормаживает/уводит в сторону;
   * по координатам: при наличии `PoseProviderFn` вычисляется вектор до
     `(x_cm, y_cm)` и тот же контур наведения;
   * при дальности ≤ `pad_radius` переход в `DESCEND`.
2. **`DESCEND`** — вертикальное снижение с текущего газа со скоростью
   180 ед/с; посадка фиксируется при нижнем ToF < 80 мм. Таймаут снижения
   3.5 с → `TIMEOUT` и `FS_DISARM`.
3. **`LANDED`** → FC переводит борт в `SWARM_STATE_CHARGING`: моторы
   выключены (`mixer.update(..., armed=false)`), `arm_count=0`,
   `await_arm_release=true` (безопасное обезоруживание и защита от
   случайного повторного взвода).
4. **`CHARGING`** (`SWARM_STATE_CHARGING`) — контроль зарядки через датчик,
   `DockNavPacket` или рост напряжения. Выход в `DISARMED` при:
   * флаге `FULL` в пакете, или
   * восстановлении батареи до `BATTERY_RETURN_MV +
     DOCK_NAV_UNDOCK_HYSTERESIS_MV` (запас 400 мВ, чтобы просадка под
     винтами не снова запускала возврат).
5. **`FALLBACK_DESCEND`** — безопасный fallback, если нет свежего маяка/
   координат, данные устарели (`DOCK_NAV_PACKET_LOSS_MS = 1000 мс`) или истёк
   таймаут наведения (`DOCK_NAV_HOMING_TIMEOUT_MS = 30 с`): контролируемое
   снижение в текущей точке, затем `FS_DISARM` по посадке/таймауту.
   `charging` при этом не выставляется (борт не на доке).
6. **`TIMEOUT`** — `FS_DISARM` (существующее безопасное поведение failsafe).

Сохранены все существующие failsafe-ветки: `ESTOP`, потеря IMU, потеря ToF/
`EMERGENCY_LAND`, критические батареи, потеря сервера/связи. В
`RETURN_TO_CHARGE` и при появлении свежего серверного управления с
`battery_policy == LAST_PASS` и `CTRL_FLAG_ARM` борт возвращается в
`SERVER_GUIDED` (override оператора). В `ARMED`/`AUTONOMOUS_SWARM` при
`LAST_PASS` переход в возврат не выполняется — миссия продолжается.

## 4. SITL (`sim/virtual_drone.py`, `sim/sim_runner.py`, `sim/swarm_intellect.py`)

* У `VirtualDrone` появилась площадка `dock_pos` (по умолчанию точка старта),
  `dock_available`, радиус `dock_pad_radius_m = 0.35`, фаза `dock_phase`
  (`IDLE/HOMING/DESCEND/CHARGING/UNDOCK_READY/FALLBACK_DESCEND/TIMEOUT`).
* `RETURN_TO_CHARGE` наводится на `dock_pos` (маяк/координаты), снижается и
  центрируется над площадкой, приземляется и переходит в
  `SWARM_STATE_CHARGING`; моторы выключены, `charging=True`.
* Модель батареи при зарядке поднимает напряжение: `battery_used_mah`
  уменьшается током `dock_charge_current_ma` (по умолчанию 1200 мА; тесты
  ускоряют заряд для короткого прогона), напряжение растёт, `charge_current_ma`
  и `charge_voltage_mv` обновляются.
* После восстановления до `BATTERY_RETURN_MV + 400 мВ` борт переходит в
  `DISARMED` (`UNDOCK_READY`), сбрасывает latch взвода; штатная последовательность
  ARM снова поднимает борт (undock/takeoff).
* При `dock_available=False`, таймауте наведения/посадки или отсутствии
  площадки выполняется fallback контролируемым снижением и `FS_DISARM` без
  зарядки.
* Override `LAST_PASS`: при низком заряде борт не уходит в возврат; если уже
  в `RETURN_TO_CHARGE` и сервер снова шлёт `ARM` с `LAST_PASS`, возврат
  отменяется (`RETURN cancelled -> SERVER_GUIDED`/ARMED).
* В снапшот SITL добавлены поля `dock_phase`, `dock_available`, `dock_pos`,
  `dock_landed`, `dock_on_pad`, `dock_distance_m`, `charge_current_ma`,
  `charge_voltage_mv`, `charging`. В `sim_runner.py` добавлены метки
  `RETURN_CHARGE`/`CHARGING`; `swarm_intellect.py` не трогает борт в
  `CHARGING` и отображает `mode=CHARGE`.

## 5. Тесты и проверка

```bash
.venv/bin/python -m unittest \
  tests.test_dock_nav \
  tests.sim.test_dock_sim \
  tests.test_protocol_policy \
  tests.server.test_battery_policy \
  tests.test_mission_lease \
  tests.sim.test_mission_lease_sim \
  tests.sim.test_resilient_tasking -v

PLATFORMIO_BUILD_DIR=/tmp/swarm_build_dock pio run -d firmware/fc
```

`tests/test_dock_nav.py` проверяет раскладку/roundtrip/CRC `DockNavPacket`,
флаги и константы, а также реальную логику `DockNav` через host-компиляцию
`firmware/fc/src/dock_nav.cpp` (g++). `tests/sim/test_dock_sim.py` проверяет
SITL-цикл «возврат → посадка на площадку → зарядка → готовность к взлёту →
взлёт», override `LAST_PASS`, fallback без площадки и таймауты
наведения/посадки.

## 6. Ограничения и дальнейшие работы

* Реальный маяк/зарядная площадка и датчик тока/напряжения не поставляются в
  репозитории; без них FC использует контролируемое снижение в текущей точке
  (штатный безопасный fallback).
* Пересылка `DockNavPacket` реализована: сервер (`server/swarm_coordinator.py`,
  `_send_dock_nav`, настройки `SWARM_DOCK_ID/X_CM/Y_CM/Z_CM/RADIUS_CM`,
  `SWARM_DOCK_NAV_PERIOD_S`, опционально `SWARM_DOCK_BEACON`,
  `SWARM_DOCK_BEARING_CDEG/RANGE_CM`, `SWARM_DOCK_VOLTAGE_MV/CURRENT_MA`,
  `SWARM_DOCK_FULL`) шлёт HMAC-подписанный пакет на CAM по UDP 5602; CAM
  проверяет подпись/CRC и пересылает его в FC UART-типом `0x0F`
  (`firmware/cam/src/main.cpp`, `uart_link.cpp`).
* Горизонтального одометра на FC нет; наведение по координатам требует
  внешнего `PoseProviderFn`. Наведение по маяку работает по пеленгу/дальности
  без координат.
* В `DESCEND` FC не удерживает горизонтальную позицию (нет локальной
  одометрии); при сильном сносе посадка может оказаться вне площадки — это
  документированное ограничение до установки локальной навигации.
* Натурный/HIL-тест «низкий заряд → площадка → зарядка» остаётся критерием
  закрытия TD-5.
