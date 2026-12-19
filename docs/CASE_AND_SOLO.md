# Кейс «пятёрка из кейса», красная кнопка, подсумок и соло-режим

Документ описывает P1-возможности ESP32-CAM: предполётный самотест и
автозапуск из кейса, физическую красную кнопку E-STOP, транспортный
подсумок (stow) и соло-режим одиночного борта без сервера/роя. Протокол
`shared/protocol.{h,py}` не менялся: используются существующие поля
(`ControlPacket`, `CamStatusPacket.reserved`, `SwarmBeaconPacket`,
`SwarmMissionPacket`) и UART-типы `CONTROL` / `MISSION_TARGET` /
`SWARM_MISSION` / `RADAR_INTERCEPT`.

## 1. Файлы и модули

| Файл | Назначение |
|---|---|
| `firmware/cam/src/preflight.h/.cpp` | чистый модуль предполётного самотеста (`CamPreflight`, проверки, порог, latch PASS/FAIL, `armCheck`) |
| `firmware/cam/src/case_autostart.h/.cpp` | автомат автозапуска из кейса (`CaseAutostart`, состояния STOWED/PREFLIGHT/WAIT_START/READY/BLOCKED/ESTOP) |
| `firmware/cam/src/cam_safety.h/.cpp` | антидребезг (`DebouncedInput`), защёлка красной кнопки (`RedButtonEstop`), подсумок (`PouchState`) |
| `firmware/cam/src/solo_mode.h/.cpp` | автомат соло-режима (`SoloMode`, OFF/PENDING/ACTIVE/EXITING, приоритеты) |
| `firmware/cam/src/cam_config.h` | новые `CAM_PREFLIGHT_*`, `CAM_RED_BUTTON_*`, `CAM_POUCH_*`, `CAM_CASE_*`, `CAM_SOLO_*` |
| `firmware/cam/src/main.cpp` | сборка снимка телеметрии, GPIO, отправка локального ESTOP/ARM, публикация статуса, интеграция режимов |
| `sim/case_launch.py` | SITL-модель 5 бортов в кейсе (preflight/autostart, отказы, кнопка/подсумок) |
| `tests/test_case_launch.py` | SITL-тесты кейса + host-компиляция C++ модулей preflight/case/safety |
| `tests/test_solo_mode.py` | host-компиляция `solo_mode.cpp` + проверки протокольных полей/состояний |

Все четыре C++-модуля не зависят от Arduino/ESP-IDF и компилируются на
хосте (`g++`/`clang++`) в тестах.

## 2. Предполётный самотест (preflight)

Выполняется **при старте** (`pollBoot`, до `CAM_PREFLIGHT_BOOT_TIMEOUT_MS`,
результат защёлкивается PASS/FAIL) и **перед каждой попыткой ARM**
(`armCheck` — свежая проверка; ARM/автозапуск блокируются, если статус не
`PREFLIGHT_PASS`).

Проверки (битовая маска `failed_checks` / `passed_checks`):

| Бит | Проверка | Условие PASS |
|---:|---|---|
| 0 | `CAMERA` | `cam.camOk()` и счётчик кадров `> 0` |
| 1 | `IMU` | свежая телеметрия FC и `TELEM_FLAG_IMU_OK` |
| 2 | `TOF` | свежая телеметрия, `TELEM_FLAG_TOF_OK`, число валидных `dist_mm[] >= CAM_PREFLIGHT_MIN_TOF_COUNT` |
| 3 | `BATTERY` | свежая телеметрия, `battery_mv >= CAM_PREFLIGHT_MIN_BATTERY_MV` |
| 4 | `UART` | UART инициализирован и телеметрия FC свежая (`telemetry_age_ms <= CAM_PREFLIGHT_TELEMETRY_TIMEOUT_MS`) |
| 5 | `WIFI` | `WiFi.status() == WL_CONNECTED` (если `CAM_PREFLIGHT_REQUIRE_WIFI=1`) |
| 6 | `SERVER` | свежий аутентифицированный `ControlPacket` с сервера (`server_age_ms <= CAM_PREFLIGHT_SERVER_TIMEOUT_MS`), если `CAM_PREFLIGHT_REQUIRE_SERVER=1` |
| 7 | `ESPNOW` | ESP-NOW инициализирован и `neighborCount() >= CAM_PREFLIGHT_MIN_ESPNOW_PEERS` (если `CAM_PREFLIGHT_REQUIRE_ESPNOW=1`) |

Пороги по умолчанию (4S LiPo, безопасные для старта):

```c
CAM_PREFLIGHT_MIN_BATTERY_MV        14000u  /* 3.5 В/банку */
CAM_PREFLIGHT_TELEMETRY_TIMEOUT_MS  1500u
CAM_PREFLIGHT_SERVER_TIMEOUT_MS     5000u
CAM_PREFLIGHT_BOOT_TIMEOUT_MS       12000u
CAM_PREFLIGHT_RETRY_MS              500u
CAM_PREFLIGHT_MIN_TOF_COUNT         2u
CAM_PREFLIGHT_MIN_ESPNOW_PEERS      0u      /* >=1 для требования роя */
CAM_PREFLIGHT_REQUIRE_WIFI          1
CAM_PREFLIGHT_REQUIRE_SERVER        1       /* 0 для соло/без сервера */
CAM_PREFLIGHT_REQUIRE_ESPNOW        1
```

Статус и отказавшие проверки видны:

* в логах: `[PREFLIGHT] status=PASS|FAIL|RUNNING failed=0x.. ...` и
  `[PREFLIGHT] missing=...`, `[PREFLIGHT] ARM blocked ...`;
* в `CamStatusPacket.reserved` (CAM-локальные биты, сервер поле игнорирует):
  `0x01` PASS, `0x02` FAIL, `0x04` E-STOP latched, `0x08` stowed,
  `0x10` case autostart, `0x20` solo active, `0x40` red button pressed,
  `0x80` forced solo;
* в периодическом логе `[SAFETY] preflight=... failed=0x.. estop=.. stowed=.. case=... solo=...`.

`CAM_PREFLIGHT_ENABLE=0` отключает требования (все проверки, кроме
базовых, становятся необязательными) — только для отладки на столе.

## 3. Автозапуск из кейса («пятёрка из кейса»)

Конфигурация:

```c
CAM_CASE_AUTOSTART            0   /* 1 = включить автомат */
CAM_CASE_OPEN_GPIO            (-1) /* концевик крышки, -1 = нет датчика */
CAM_CASE_OPEN_ACTIVE_LOW      1
CAM_CASE_OPEN_DEBOUNCE_MS     50u
CAM_CASE_AUTOSTART_DELAY_MS   1000u /* пауза после открытия/снятия с подсумка */
CAM_CASE_REQUIRE_SERVER       1    /* ждать сервер перед READY */
CAM_CASE_ARM_ON_READY         1
CAM_CASE_ARM_PERIOD_MS        100u
```

Состояния `CaseAutostart`:

1. `DISABLED` — `CAM_CASE_AUTOSTART=0`.
2. `STOWED` — подсумок активен (`stowed`) или крышка закрыта
   (`case_open=false`). ARM/автозапуск запрещены.
3. `PREFLIGHT` — кейс открыт: CAM ждёт `PREFLIGHT_PASS` (и выдерживает
   `CAM_CASE_AUTOSTART_DELAY_MS`). При `PREFLIGHT_FAIL` → `BLOCKED`.
4. `BLOCKED` — самотест не пройден; ARM запрещён. При восстановлении
   условий и повторном PASS → `WAIT_START` (main периодически повторяет
   `armCheck` с интервалом `CAM_PREFLIGHT_RETRY_MS`).
5. `WAIT_START` — самотест PASS, CAM ждёт сервер/условие старта
   (`CAM_CASE_REQUIRE_SERVER`). Потеря сервера или preflight → назад.
6. `READY` — условие выполнено; CAM шлёт в FC idle-ARM `ControlPacket`
   (`CTRL_FLAG_ARM | CTRL_FLAG_ANGLE_MODE | CTRL_FLAG_ALT_HOLD`,
   `throttle=0`) каждые `CAM_CASE_ARM_PERIOD_MS`, **только если**
   `armCheck` снова PASS и нет E-STOP/подсумка.
7. `ESTOP` — защёлкнута красная кнопка; ARM запрещён.
8. `BLOCKED` также при `PREFLIGHT_FAIL` в `READY/WAIT_START`.

`CAM_CASE_REQUIRE_SERVER=0` позволяет стартовать без сервера (например,
соло-борт). При этом для прохождения preflight без сервера нужно также
`CAM_PREFLIGHT_REQUIRE_SERVER=0` (и при необходимости
`CAM_PREFLIGHT_MIN_ESPNOW_PEERS=0`).

Ограничение реальной связки CAM↔FC: автозапуск рассчитан на старт FC из
`SWARM_STATE_DISARMED` (обычное включение). Если FC находится в защёлке
`FS_DISARM` после E-STOP, для снятия нужен штатный цикл оператора/сервера
(пакет без `ARM`, затем `ARM`), см. логику FC `await_arm_release`.

## 4. Красная кнопка E-STOP

Конфигурация:

```c
CAM_RED_BUTTON_GPIO            (-1) /* -1 = отключено */
CAM_RED_BUTTON_ACTIVE_LOW      1    /* 1: нажатие = GND, 0: нажатие = 3.3 В */
CAM_RED_BUTTON_DEBOUNCE_MS     50u
CAM_RED_BUTTON_ESTOP_REPEAT_MS 50u
```

Работа:

* GPIO опрашивается в сетевой задаче (тик 5 мс), дребезг подавляется
  `DebouncedInput` (стабильное состояние должно продержаться
  `CAM_RED_BUTTON_DEBOUNCE_MS`).
* По фронту нажатия защёлкивается локальный E-STOP (`RedButtonEstop`),
  лог `[ESTOP] red button pressed -> local E-STOP latched`.
* Немедленно и затем каждые `CAM_RED_BUTTON_ESTOP_REPEAT_MS` в FC по UART
  уходит локальный `ControlPacket`:
  `flags = CTRL_FLAG_LOCAL_GUIDE | CTRL_FLAG_ESTOP`, `throttle=0`;
  FC трактует его как `local_ctrl` и защёлкивает `FS_DISARM`.
* Пока защёлка активна: входящие серверные `ControlPacket` не могут
  взвести борт — `ARM` снимается, выставляется `ESTOP`, `throttle/roll/
  pitch/yaw_rate=0`; локальные guide-пакеты камеры не отправляются (чтобы
  не перетереть локальный ESTOP-слот в FC).
* В beacon: `status=SWARM_ROLE_EMERGENCY_LAND`,
  `flags |= BEACON_FLAG_EMERGENCY_LAND`; в `CamStatusPacket.reserved`
  биты `ESTOP_LATCHED` и `RED_BUTTON_PRESSED`.
* Сброс защёлки возможен **только** при одновременном выполнении:
  1. кнопка физически отпущена (debounced `pressed == false`);
  2. получен явный сброс оператора/сервера одним из способов:
     * `ControlPacket.reserved & 0x80` (`CAM_CTRL_RESERVED_ESTOP_RESET`);
     * `CamConfigPacket.reserved & 0x8000` (`CAM_CFG_RESERVED_ESTOP_RESET`);
     * серверный handshake: пока защёлка активна, сервер присылал
       `ControlPacket` с `CTRL_FLAG_ESTOP`, а затем снял этот флаг.
     Обычный поток серверных ARM-пакетов без E-STOP защёлку не сбрасывает.

### Монтаж и помехозащита

* Кнопка — нормально-разомкнутая, между выбранным GPIO и GND (для
  `ACTIVE_LOW=1`) или 3.3 В (для `ACTIVE_LOW=0`).
* Внешняя подтяжка **10 кОм** к 3.3 В (или GND для active-high) у разъёма;
  внутренняя подтяжка ESP32 слабая и не заменяет внешнюю на длинном кабеле.
* Последовательно с сигналом — резистор **100–470 Ом**, параллельно
  GPIO–GND — керамика **100 нФ**, рядом с разъёмом — ESD-супрессор
  (например, PESD3V3L1BA / SMF3.3A). Экран кабеля к GND только со стороны
  CAM.
* Не использовать strapping-пины (GPIO0/2/12/15) и занятые камерой/IR/UART
  пины; по умолчанию `CAM_RED_BUTTON_GPIO=-1`, конкретный свободный GPIO
  задаётся `build_flags`.
* Дребезг механической кнопки 5–20 мс; `CAM_RED_BUTTON_DEBOUNCE_MS=50`
  оставляет запас. Не уменьшать ниже 20 мс без осциллографа.

## 5. Подсумок (транспортный режим / stow)

Конфигурация:

```c
CAM_POUCH_GPIO        (-1) /* -1 = отключено */
CAM_POUCH_ACTIVE_LOW  1
CAM_POUCH_DEBOUNCE_MS 50u
CAM_POUCH_FORCE_STOWED 0
```

* Концевик подсумка/кейса замыкается при укладке борта (`stowed=true`).
* В `stowed`: `CaseAutostart` → `STOWED`, ARM/автозапуск запрещены,
  серверные ARM-пакеты теряют `CTRL_FLAG_ARM` и обнуляют throttle; если
  телеметрия FC всё же показывает взведённое состояние, CAM дублирует
  локальный ESTOP. Локальные guide-пакеты камеры не отправляются.
* `PouchState::armAllowed()` — чистый предикат для тестов и проверок;
  статус виден в `CamStatusPacket.reserved` (бит `STOWED`) и логе
  `[POUCH] STOWED -> arm blocked` / `OPEN -> arm allowed`.
* Выход из подсумка/открытие крышки запускает штатный `PREFLIGHT` →
  `WAIT_START` → `READY` (с задержкой `CAM_CASE_AUTOSTART_DELAY_MS`).

## 6. Соло-режим (один борт без сервера/роя)

Конфигурация:

```c
CAM_SOLO_MODE            1    /* 0=off, 1=auto, 2=forced */
CAM_SOLO_ENTER_GRACE_MS  1500u
CAM_SOLO_EXIT_GRACE_MS   500u
CAM_SOLO_RADAR_TTL_MS    3000u
CAM_SOLO_AUTO_ARM        0    /* 1 = ARM idle в соло после preflight */
```

Автомат `SoloMode`:

* `OFF` — соло выключено или сервер/соседи присутствуют.
* `PENDING` — серверная связь потеряна и свежих ESP-NOW соседей нет;
  выжидается `CAM_SOLO_ENTER_GRACE_MS` (гистерезис против кратковременных
  пропаданий).
* `ACTIVE` — соло-режим: CAM продолжает локальную детекцию цели и
  локальное наведение через существующий UART `CONTROL` с
  `CTRL_FLAG_LOCAL_GUIDE | CTRL_FLAG_TARGET_FOUND`; приоритеты:
  1. собственная цель (`SOLO_PRIORITY_TARGET`);
  2. свежий `RadarInterceptPacket` (`SOLO_PRIORITY_RADAR`, CAM повторяет
     его в FC каждые `CAM_MISSION_TX_PERIOD_MS` пока возраст ≤
     `CAM_SOLO_RADAR_TTL_MS`);
  3. поиск (`SOLO_PRIORITY_SEARCH`).
* `EXITING` — вернулся сервер (или появился свежий сосед); в течение
  `CAM_SOLO_EXIT_GRACE_MS` локальное наведение отключено, затем `OFF` и
  штатный `SERVER_GUIDED`.

Правила безопасности и публикации:

* пока `ACTIVE`, не-ESTOP серверные `ControlPacket` подавляются
  (`suppress_server_control`), чтобы не было конфликтующих команд;
  серверный `ESTOP` всегда проходит;
* `red_estop_latched`, `stowed`, `emergency` (FS_DESCEND/FS_DISARM/
  EMERGENCY_LAND/ERROR) переводят автомат в `OFF`: локальное наведение и
  ARM запрещены;
* `arm_requested` только при `CAM_SOLO_AUTO_ARM=1`, `PREFLIGHT_PASS`,
  отсутствии E-STOP/подсумка и невзведённом FC; ARM отправляется как
  обычный idle `ControlPacket` (без `LOCAL_GUIDE`) до появления признака
  armed в телеметрии, затем CAM переходит на локальное наведение;
* публикация без изменения протокола: beacon
  `flags = BEACON_FLAG_AUTONOMOUS | BEACON_FLAG_DEAD_HAND`,
  роль `SWARM_ROLE_AUTONOMOUS_SEARCH` (поиск) или
  `SWARM_ROLE_AUTONOMOUS_TRACK` (цель/радар), mission mode
  `SWARM_MISSION_MODE_AUTONOMOUS` (+ `MISSION_FLAG_TARGET_FOUND`);
  в `CamStatusPacket.reserved` — бит `SOLO_ACTIVE` (`SOLO_FORCED` для
  режима 2), лог `[SOLO] ...`;
* dead-hand защёлка и безопасные правила (preflight, E-STOP, подсумок)
  сохраняются.

## 7. SITL-сценарий `sim/case_launch.py`

Чистая Python-модель (без PyBullet): 5 бортов в кейсе, зеркалит
`preflight.cpp` и `case_autostart.cpp`.

```bash
.venv/bin/python sim/case_launch.py --drones 5
.venv/bin/python sim/case_launch.py --fault 3:battery_low
```

Поддерживаемые отказы (`set_fault` / `--fault`):
`battery_low`, `battery_mv`, `camera_fail`, `camera_frames`, `uart_down`,
`imu_fail`, `tof_missing`, `tof_ok`, `tof_count`, `wifi_down`,
`espnow_down`, `espnow_peers`, `telemetry_stale`, `server_link_down`.
Также моделируются `open_case/close_case/start_server/stop_server`,
`press_red_button/release_red_button/reset_estop`.

## 8. Сборка и тесты

```bash
pio run -d firmware/cam
.venv/bin/python -m unittest tests.test_case_launch tests.test_solo_mode
```

Релевантные существующие тесты (не изменялись):
`tests.test_protocol_policy`, `tests.test_radar_protocol`,
`tests.test_assess_protocol`, `tests.test_mission_lease`.

## 9. Ограничения

* Выделенного бита/роли «solo» в `shared/protocol` нет (все 8 бит beacon
  flags заняты); соло публикуется существующими `AUTONOMOUS` + `DEAD_HAND`
  флагами и ролями `AUTONOMOUS_SEARCH/TRACK`. Для отдельного
  `BEACON_FLAG_SOLO` потребуется изменение `shared/protocol.{h,py}` и
  серверной обработки — не делалось в этой задаче.
* Явный сброс E-STOP через `reserved`-бит: в веб-консоли добавлена команда
  `RESET CAM E-STOP` (`reset_cam_estop`, `server/web_console.py`), которая
  пульсирует `SWARM_CTRL_RESERVED_CAM_ESTOP_RESET = 0x80` в одном подписанном
  `ControlPacket` (CAM забирает бит и очищает его перед пересылкой в FC;
  тест `tests/server/test_cam_estop_reset.py`). Альтернативный путь —
  серверный E-STOP и его снятие (handshake).
* Соло-режим без сервера может использовать только последний полученный
  (или ретранслированный) `RadarInterceptPacket` в пределах
  `CAM_SOLO_RADAR_TTL_MS`; новый радарный целеуказатель без сервера
  недоступен.
* Автозапуск из кейса на реальном железе требует стендовой проверки
  UART CAM↔FC (физическая проводка, `CAM_CASE_OPEN_GPIO`,
  `CAM_RED_BUTTON_GPIO`, `CAM_POUCH_GPIO`), а также проверки дребезга/ESD.
* `CAM_SOLO_AUTO_ARM=1` и старт без сервера требуют
  `CAM_PREFLIGHT_REQUIRE_SERVER=0`; по умолчанию preflight требует сервер.
* Пин подсумка/кнопки по умолчанию отключены (`-1`), чтобы не конфликтовать
  с распиновкой камеры, IR (GPIO12/13), UART (GPIO14/15), flash (GPIO4),
  LED (GPIO33) и strapping-пинами.
