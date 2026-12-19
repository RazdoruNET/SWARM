# Матрица соответствия сайта dedswarm.ru и кода

Документ фиксирует разрыв между обещаниями сайта и реализацией в репозитории.
Статусы:

- `✅` — реализовано в коде и покрыто тестом/SITL;
- `🟡` — реализовано частично или только в SITL/протоколе;
- `🧩` — коммерческая возможность «под заказчика»: публичная реализация не публикуется;
- `🛠` — техдолг: запланировано, но ещё не реализовано;
- `❌` — отсутствует.

## Решения по спорным пунктам

| Вопрос | Решение |
|---|---|
| Низкий заряд | По умолчанию `RETURN_TO_CHARGE` (возврат на зарядную площадку/док); оператор может выбрать `LAST_PASS` |
| Ретрансляция | 3 хопа (`SWARM_RELAY_DEFAULT_TTL = 3`) |
| Бортовая CNN | int8 fixed-point (веса/активации int8, int32-накопление); TFLite Micro/ESP-DL — опциональная обёртка |
| Поражающие/специальные модули | Индивидуально под заказчика, публично не реализуются; на сайте остаётся описание с формулировкой «поставляется по отдельному ТЗ» |
| Бричинг, окна/балконы, тепловизор, дым, акустика/оптика | Техдолг с последующей реализацией — см. [TECH_DEBT.md](./TECH_DEBT.md) |

## Проверка по разделам сайта

| Раздел сайта | Статус | Что уже есть | Что осталось / эпик |
|---|---|---|---|
| Навигация без GPS, стабилизация, 5×ToF, бампер, failsafe | ✅ | `firmware/fc/src/main.cpp`: 1000 Гц, PID/IMU/миксер, 200 мс потеря сервера, бампер 450 мм; `tof_array.cpp` | — |
| «Мгновенный старт», кейс с 5 дронами | 🟡 | SITL поддерживает 5 дронов по умолчанию (`train_all_cycle.py`) | Механика кейса, автозапуск, предполётный самотест — P1 |
| Избирательность: вооружён / гражданский, брошенное оружие | ✅/🟡 | `AssessmentPacket` (34 Б, `SWAS`, UDP 5601) в `shared/protocol`; CAM классифицирует `WHITE_FLAG`/`DROPPED_WEAPON`/`CIVILIAN`/`ARMED`, не публикует не-угрозу как threat/local guide, снимает dead-hand claim, шлёт пакет и `[ASSESS]`; сервер валидирует seq/replay/TTL, снимает общий контакт/claim/трекер при не-угрозе и восстанавливает при повторной агрессии `RE_ARM`; SITL `SwarmMind.apply_assessment`; веб-консоль показывает `assessment_state`/`assessment_non_threat`; тесты `test_assess_protocol.py`, `test_assess.py`, `test_assess_sim.py` | CAM ASSESS работает в autonomous RGB565; JPEG/server-guided путь бортового ASSESS — P1; распределённый аукцион по каждому контакту — P1 |
| Роевой слой ESP-NOW: 15 Гц, уклонение, высоты, relay | ✅ | 15 Гц beacon (`cam_config.h`), multi-hop TTL=3 (`shared/protocol.h`), ретрансляция и SITL-тест `test_relay_hops.py` | — |
| CQB: двойки, входы, slicing, carousel, змейка | 🟡 | `sim/cqb_tactics.py`, тесты `test_cqb_tactics.py` | Перенос waypoint/CQB-ролей в реальный `AutonomousNav` — P1 |
| Бричинг, светозвук, лестницы, окна/балконы | 🛠 | В SITL есть маршрут «bypass» и метки stairwell; физического вскрытия нет | Реестр техдолга: отдельный hardware-модуль и сценарии |
| CSI: спектрограмма, классификатор, комната/стена, карта | ✅/🟡 | Приём CSI, RMS-score, доминирующая частота, per-link спектрограмма `[12×16]` (`freq_hz`, `time_s`, `power_db`, `scale=dB_rel_max`), классификатор `none/human/interference` с `confidence` и признаками (`human_band_ratio`, `periodicity`, `snr_db`), путь `direct/attenuated/behind_wall`, зоны `rx-<mac>`, мультилинковая сводка `hypothesis/human_zones/interference_zones`, non-metric overlay `OccupancyMap.csi_overlay` с якорем на приёмнике, canvas-спектрограмма и fusion-сводка в веб-консоли; тесты `test_wifi_sensing.py`, `test_csi_pipeline.py` | Метрические координаты CSI-зон (сейчас link-level зоны и overlay без геометрии) — P1; калибровка на объекте — стенд |
| Сценарий «пятёрка из кейса» | 🟡 | 5-дроновые сценарии SITL | Кейс и автозапуск — P1 |
| Сценарий ПВО: радарный купол → перехват пятёркой | ✅/🟡 | Прошивки радаров V1/V2; `RadarTracker` (UDP 5604): `RadarTrack/Status`, X/Y/Z, TTL, назначение UAV-треков 5 бортам; сервер шлёт `RadarInterceptPacket` (UDP 5602 + HMAC) и `CTRL_FLAG_RADAR_INTERCEPT`; CAM проверяет/пересылает в FC (`0x0D`) и включает LED; FC наводится по пеленгу/высоте; SITL `VirtualDrone` — 3D pure pursuit пяти бортов; тесты `test_radar_tracking.py`, `test_radar_intercept.py`, `test_radar_intercept_sim.py`; проверено на реальном CAM (лог `[RADAR] intercept`, LED) | Реальная 3D-навигация FC к точке перехвата без локальной одометрии (TD-5); стендовая UART-проверка CAM↔FC с физической проводкой — P1 |
| Проект А «Периметр»: БПФ, CFAR, пакет, RS-485, 1PPS | ✅/🟡 | `firmware/perimeter`: FFT 4096/1024, Blackman-Harris, CFAR-медиана, 3/6 окон, `MagUnifiedPacket` 36 Б CRC16, счётчик 1PPS | Триангуляция нескольких постов на сервере — P1 |
| Проект Б «Борт»: RPM-маскирование, БПФ 512, ~40 мс, `TARGET_LOCK` | ✅/🟡 | `firmware/onboard`: FFT 512, hop 128, 2 окна, RPM-маска, слепое отбеливание, pin `TARGET_LOCK`, `ThreatAlert`; FC отправляет `TelemetryRpmPacket` 50 Гц (throttle 0..2000, `VALUE_IS_THROTTLE`), читает `MagUnifiedPacket/ThreatAlert` (`0x09`), логирует `[FC] mag alert`, выставляет `TELEM_FLAG_TARGET_FOUND`; сборка FC проходит | Стендовая проверка FC ↔ `onboard`/`mag_receiver` с реальной проводкой UART1 (FC GPIO14/5 ↔ ONBOARD GPIO16/17) и калибровкой RPM-маски — P1 |
| Бортовая нейросеть ESP32-CAM | ✅/🟡 | int8-веса и активации 16×16, int32-накопление, fixed-point requant, PSRAM workspace 2.5 КБ, candidate-фильтр, три модели: white flag, weapon и «дрон с зарядом» (`charge_cnn.h/.cpp`, `TARGET_TYPE_DRONE_CHARGE=6`); адаптер `tiny_cnn.h` (`SWARM_CNN_BACKEND=0/1/2`: fixed-point / TFLite Micro / ESP-DL shim); экспорт и хост-сверка `export_cnn_to_firmware.py --kind flag\|weapon\|charge --verify` (int8 max err ≤0.08); `tools/bench_cnn.py` (~79k MACs, 2.5 КБ workspace, оценка ESP32 ~2.5 мс); серверный `VisionEngine` детектит `drone_charge`; тесты `test_charge_cnn.py`, `test_cnn_export_int8.py`, `test_cnn_vision.py` | Вендоринг именно TFLite Micro/ESP-DL как отдельной зависимости (сейчас абстрактный адаптер) — P1; замер на реальном ESP32-CAM — стенд |
| Подсумок, красная кнопка, соло-режим | ❌/🟡 | Автономный режим CAM при потере сервера; соло-перехват в SITL | Подсумок, кнопка, клапан, самотест и соло-перехват — P1 |
| Сменные модули до 200 г, таран, электрошок, pyro | 🧩/🟡 | В SITL: pyro-сценарий, роль `shock`; 60 г заряд | Публично не реализуются; интерфейс полезной нагрузки и закрытая поставка по ТЗ |
| Dead hand: флаг, аукцион, лидер, патруль, возврат | ✅/🟡 | SITL `swarm_intellect.py`, `resilient_tasking.py`; тесты; CAM: защёлка `BEACON_FLAG_DEAD_HAND` после потери сервера, выбор лидера `min(id)` по свежим соседям, роль `AUTONOMOUS_PATROL` без цели, приоритетный claim (младший ID с `TARGET_FOUND`), снятие claim при потере цели/приоритете соседа, ring-перехват сектора выпавшего соседа с логом `[DEAD-HAND] sector takeover`, использование `sector/altitude` из Mission Lease; проверено на реальном CAM при остановке сервера: `mothership link lost -> latched`, `leader=d88`, `role=PATROL`, `claim target/released`, возврат `SERVER_GUIDED` | Полноценный распределённый аукцион по каждому контакту через общие поля beacon/mission и физическое исполнение CAM↔FC без UART-проводки — P1 |
| Mission Lease | ✅/🟡 | `MissionLeasePacket` (32 Б, UART `0x0E`) в `shared/protocol.{h,py}`; сервер шлёт контракт каждые 2 с и при смене политики (epoch растёт), поля: mission_id/epoch/seq/сектор/резервный сектор/высота/TTL/policy; CAM проверяет HMAC/CRC/epoch, применяет высоту и пересылает в FC (`0x0E`); FC хранит epoch/seq, применяет `altitude_layer_mm` и `battery_policy`; SITL bridge/`VirtualDrone` принимают lease и отбрасывают старые epoch; тесты `test_mission_lease.py`, `test_mission_lease_sim.py`; проверено на реальном CAM (`[LEASE] epoch=1 ... alt=500mm`, `/api/state lease_epoch/lease_altitude_mm`) | Физическая UART-проводка CAM↔FC и стендовая проверка исполнения lease на FC — P1 |
| Возврат на зарядку / последний заход | 🟡 | Протокол `battery_policy`, сервер/веб-консоль, SITL-возврат (`RTB`/`CHARGE`), FC-состояние `RETURN_TO_CHARGE`, тесты `test_protocol_policy.py`, `test_battery_policy.py`, `test_resilient_tasking.py` | Реальная док-навигация/зарядная площадка: сейчас FC выполняет контролируемое снижение; нужна локальная навигация/маяк — P0/P1 |
| Под огнём, дымом, пожаром; ИК/оптика/акустика/камера; тепловизор | 🟡/🛠 | ИК-резерв 1.2 с (`firmware/cam`), камера; уклонение под огнём в SITL | Реальные датчики/каналы и поведение дым/пожар/тепловизор — техдолг |
| Карта помещений, 0.5 м, `map=%`, общая видимость | ✅/🟡 | `server/occupancy_map.py`, SITL `SharedVisibility`, тесты карты; CAM-роль MAPPING | Полноценный shared visibility на сервере и реальная навигация MAPPING — P1 |
| Рекон потерянного борта, `ReconTests` | 🟡 | SITL `RECON`, `ReconTests`; серверный `recon_request` | Таймаут/снятие/автодиспетчеризация на сервере; реальный полёт — P1 |
| Архитектура L1/L2/L3, порты, UART, CRC16 | ✅ | 1000 Гц, 15 Гц, 5600/5601/5602, 1400 Б, UART 921600, IR 57600, CRC16, HMAC | Задержки `<3 мс/хоп` и `≤60 мс` — стендовые измерения |
| Симуляция, 7 ракурсов, YOLO/HSV/ArUco, датасеты | ✅/🟡 | PyBullet SITL, 7 камер `tools/swarm_battle_real.py`, YOLO/HSV/ArUco, синтетические датасеты | SITL — Python-модель протокола, не запуск реальных прошивок |
| Техдолг: бричинг, окна/балконы, тепловизор, дым, акустика/оптика | 🛠 | — | См. [TECH_DEBT.md](./TECH_DEBT.md) |

## Definition of Done для «100%»

1. Публичное обещание закрыто кодом, тестом (unit/SITL), документацией и, где применимо, стендовым протоколом.
2. Коммерческое обещание (`🧩`) имеет публично-безопасное описание и закрытую реализацию по ТЗ; в публичном репозитории его кода нет.
3. Техдолг (`🛠`) не считается закрытым до фактической реализации; он ведётся в [TECH_DEBT.md](./TECH_DEBT.md).
4. Каждая строка сайта имеет ссылку на эту матрицу и ответственного.
