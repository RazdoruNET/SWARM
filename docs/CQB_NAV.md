# CQB-навигация: роли, waypoint-машина и интеграция в FC

Документ закрывает P1 «CQB: двойки, входы, slicing, carousel, змейка»:
тактические роли и waypoint-последовательности из SITL (`sim/cqb_tactics.py`)
перенесены в реальный автономный тракт полётного контроллера
(`firmware/fc/src/cqb_nav.{h,cpp}` + `firmware/fc/src/main.cpp`).
Протокол `shared/` не менялся.

## 1. Модуль и роли

`firmware/fc/src/cqb_nav.{h,cpp}` — чистый C++ без Arduino/FreeRTOS, поэтому
компилируется в host-тесте `tests/test_cqb_nav.py` (по аналогии с
`dock_nav`). Модуль не зависит от `shared/protocol.h`; все входы
инжектируются через `CqbNavInput`/`CqbTarget`, выход — `CqbNavOutput`
(roll/pitch/yaw-rate/throttle), который в `main.cpp` подаётся в существующий
`mixer.update(...)` с `angle_mode = true`.

Роли пар (совпадают с `CqbPlanner.role_for` в SITL):

| Роль | Значение | Сторона | Поведение |
|---|---:|---|---|
| `CQB_ROLE_LEAD` (point) | 0 | `side = +1` (лево) | первый входит, «крюк»/buttonhook, держит дальнюю точку сектора |
| `CQB_ROLE_WING` | 1 | `side = -1` (право) | stack позади лидера, свой сектор, держит ближнюю точку |

`CQB_WING`/`CQB_LEAD` в `main.cpp` определяются по чётности `drone_id`:
нечётный — lead, чётный — wing (пары `(1,2)`, `(3,4)`), `pair_size = 2`.
Сектор берётся из `MissionLeasePacket.sector_id`.

## 2. Waypoint-машина и фазы

Состояния (`CqbState`):

* `IDLE` — нет маршрута;
* `NAVIGATING` — выполняется маршрут или timed hold;
* `COMPLETE` — маршрут пройден, удержание позиции (hover-hold);
* `SAFE_HOLD` — нет цели/маршрута, устарели цель или ToF;
* `TIMEOUT` — превышен таймаут waypoint/миссии, безопасное удержание.

Фазы (`CqbPhase`, выводятся из тактики текущей waypoint): `MOVE`, `SNAKE`,
`SLICE`, `STACK`, `BREACH`, `ENTRY`, `CAROUSEL`, `HOLD`, `COMPLETE`,
`SAFE_HOLD`, `TIMEOUT`.

Тактики waypoint (`CqbTactic`): `move`, `slice`, `stack`, `breach`,
`entry`, `carousel`, `snake`, `hold`.

Маршрут входа в комнату (`CqbNav::planRoomEntry`) строится вокруг якоря
цели `T=(x,y)` из точки старта/позы `O`:

1. **SNAKE (змейка/колонна)** — если дистанция подхода `> 2.2 м`: точки с
   шагом ~0.7 м; базовое смещение строя `CQB_FORMATION_AMP_M * side`, на
   нечётных точках добавляется `CQB_SNAKE_AMP_M` (как в SITL).
2. **SLICE (slicing the pie)** — две точки дуги вокруг внешнего угла:
   `CQB_SLICE_FAR_LAT_M (0.56 м)` и `CQB_SLICE_NEAR_LAT_M (0.20 м)` в
   сторону роли, отступ назад `0.10 м`, взгляд (`face_xy`) в комнату,
   медленная скорость (`CQB_SPEED_SLOW`). Для «горячей» комнаты
   (`contacts_in_room > 0`, urgent) slicing пропускается — как в SITL.
3. **STACK / BREACH** — lead: `outside + left*side*0.32 м`; wing: позади
   `outside - dir*0.22 + left*0.28 м`. При контактах waypoint получает
   тактику `BREACH` и `hold_ms = 550` (breach hold).
4. **ENTRY** — точка входа за порогом (`CQB_ENTRY_BACK_M = 0.35 м`),
   радиус `0.20 м`, взгляд на центр комнаты.
5. **Сектор комнаты / CAROUSEL** — при `pair_size >= 2` каждый борт идёт в
   свой сектор (lead — лево, wing — право): ближняя/дальняя точки
   (`CQB_SECTOR_LAT_M = 0.45 м`) и центр. Карусель чередует bound/cover:
   lead удерживает дальнюю точку (`300 мс`), wing — ближнюю, затем меняются;
   после — центр комнаты. Одиночный борт получает serpentine из трёх точек
   без carousel.

Отдельные планировщики: `planSnakeCorridor(from, to)` — змейка/колонна
между двумя точками; `planCarousel(center, radius, cycles)` — циклы
bound/cover вокруг точки с чередованием удержаний по ролям;
`setWaypoints(...)` — явный список (без требования свежей цели).

### Исполнение waypoint

* При `pos_valid=true` прибытие определяется по расстоянию до waypoint
  (`<= max(0.05, radius)`).
* При `pos_valid=false` (текущий FC без локальной одометрии) борт летит по
  пеленгу сегмента (от предыдущей waypoint/старта) и продвигается по
  оценке пути `CQB_CRUISE_SPEED_MPS * speed_scale * dt`, только когда
  heading выровнен и нет препятствия.
* Timed hold (`hold_ms`) удерживает позицию (нулевые roll/pitch/yaw) и
  продолжает маршрут по истечении времени.
* Таймауты: `CQB_WAYPOINT_TIMEOUT_MS = 12 с` на waypoint и
  `CQB_MISSION_TIMEOUT_MS = 60 с` на маршрут; по истечении — `TIMEOUT` и
  безопасное удержание.
* Завершение маршрута — `COMPLETE`, нулевые угловые задания, altitude hold.

## 3. Входы и управление

`CqbNavInput` (реальные источники FC):

* `now_ms`, `dt`, `yaw_deg` — время и курс из IMU/Madgwick;
* `tof_front/left/right/down_mm`, `tof_fresh` — ToF-массив:
  front guard (`< 250 мм` — стоп по тангажу, `< 700 мм` — плавное
  замедление), боковое центрирование по left/right, altitude hold по down
  (`CQB_HOVER_THROTTLE=500`, `CQB_ALT_KP=0.5`, clamp 280..820);
* `pos_valid/pos_x_m/pos_y_m` — опциональная локальная горизонтальная
  одометрия относительно точки старта (хук на будущее: optical flow/UWB);
* `altitude_layer_mm` — эшелон из lease.

`CqbTarget` (якорь/цель):

* в `main.cpp` при свежем `RadarInterceptPacket` (`x_cm/y_cm/z_cm/range_cm`
  в системе радарного узла) или при свежем shared-vision векторе
  (`SwarmMissionPacket.target_rel_cm`, body-frame, поворачивается по yaw);
* `sector_id`, `task_type` из `MissionLeasePacket`;
* `contacts_in_room` — 1 при активном магнитном алерте (`mag_alert_active`),
  иначе 0 (обычный вход со slicing; при контакте — breach hold).

Устаревание цели: `CQB_COMMAND_TIMEOUT_MS = 2500 мс`; при отсутствии
свежей цели/маршрута, устаревшей цели или устаревшем ToF модуль выдаёт
безопасное удержание (нулевые roll/pitch/yaw, throttle altitude hold) и
никогда не даёт неконтролируемый стоп моторов.

## 4. Интеграция в `firmware/fc/src/main.cpp`

* В `SWARM_STATE_AUTONOMOUS_SWARM` при `cqb_engaged` вместо
  `nav.update(...)`/`computeRadarGuidance(...)` вызывается
  `cqb_nav.update(...)`; ToF-bumper и floor guard применяются поверх как
  раньше.
* CQB **выключен по умолчанию**. Включение (любое из):
  * свежий `MissionLeasePacket` с битом `SWARM_LEASE_FLAG_CQB = 0x04` в
    `lease.flags` (определён в `shared/protocol.{h,py}`); сервер включает его
    при `SWARM_CQB=1` (`server/config.py`, `_send_mission_lease`); свежесть
    lease — `FC_CQB_LEASE_TTL_MS = 3000 мс`;
  * compile-time `-DFC_CQB_NAV_FORCE=1` (отладочный принудительный режим,
    по умолчанию `0`);
  * код модуля всегда компилируется при `FC_USE_CQB_NAV=1` (по умолчанию),
    можно полностью исключить `-DFC_USE_CQB_NAV=0`.
* Если lease с битом CQB пропал, либо борт вышел из
  `AUTONOMOUS_SWARM`, либо lease больше не запрашивает CQB — `cqb_nav.reset()`
  и тракт возвращается к прежнему `AutonomousNav` (trained policy /
  wall-follower / radar guidance). Существующие режимы, failsafe, bumper,
  altitude hold, dock-return не изменены.
* Логи: `[FC] cqb state=... phase=... wp=i/n role=lead|wing sector=...`.
  При смене состояния/фазы или раз в секунду.

## 5. Тесты и сборка

Host-тест чистого C++ модуля (компиляция `g++` внутри unittest):

```bash
.venv/bin/python -m unittest tests.test_cqb_nav -v
```

Проверяются: роли lead/wing (slice/stack/сектор/змейка/carousel), breach
hold, последовательность waypoint с timed hold и завершением, таймауты
waypoint/миссии, безопасное удержание без цели/при устаревшей цели/ToF,
ToF obstacle guard + altitude hold, dead-reckoning без одометрии,
отдельные планировщики `planSnakeCorridor`/`planCarousel`.

Согласование SITL ↔ FC и связанные тесты:

```bash
.venv/bin/python -m unittest \
  tests.test_cqb_nav \
  tests.sim.test_cqb_tactics \
  tests.sim.test_cqb_nav -v
```

`tests/sim/test_cqb_nav.py` сверяет роли (`role_for`), константы
slice/stack/breach/змейки/carousel и имена тактик между
`sim/cqb_tactics.py` и `firmware/fc/src/cqb_nav.{h,cpp}`, а также
opt-in активацию в `main.cpp`.

Сборка прошивки (приватный build-dir):

```bash
PLATFORMIO_BUILD_DIR=/tmp/swarm_build_cqb pio run -d firmware/fc 2>&1 | tail -20
```

## 6. Ограничения

* **Нет локальной метрической одометрии (TD-5).** На реальном FC нет
  `x/y`-позиции; `pos_valid=false`, поэтому продвижение по waypoint идёт по
  пеленгу сегмента + оценке времени/скорости (dead-reckoning). Дрейф,
  ветер и проскальзывание не компенсируются. При появлении optical
  flow/UWB достаточно передать `pos_valid=true` и `pos_x_m/pos_y_m` в
  `CqbNavInput`.
* **Нет карты помещений на FC.** Геометрия комнаты/секторов синтезируется
  вокруг якоря цели по фиксированным размерам (`CQB_ROOM_STANDOFF_M`,
  `CQB_SECTOR_LAT_M` и т.п.), а не по реальной карте, как в SITL
  `TacticalMap`/`CqbPlanner`. Многокомнатные маршруты и lane sweep на FC не
  строятся.
* **Система координат.** `RadarInterceptPacket` задан относительно радарного
  узла; FC использует его как якорь в системе точки старта (предполагается
  совпадение/близость узла и старта). Shared-vision вектор body-frame
  пересчитывается по текущему yaw без учёта пройденного пути.
* **Протокол:** бит `SWARM_LEASE_FLAG_CQB = 0x04` добавлен в
  `shared/protocol.{h,py}` и включается сервером через `SWARM_CQB=1`;
  `FC_LEASE_FLAG_CQB` в прошивке имеет то же значение. Доступен также
  отладочный `FC_CQB_NAV_FORCE`.
* **ToF-защита упрощённая**: front stop/slow и боковое центрирование; нет
  полного обхода препятствий/поиска открытой стороны.
* **Carousel** реализован как детерминированное чередование bound/cover по
  ролям с фиксированным hold (300 мс); нет рандеву/синхронизации между
  бортами (межбортовая связь в FC не используется).
* **Безопасное состояние** — это hover-hold (нулевые углы, altitude hold),
  а не автоматическая посадка; посадка/возврат остаются за существующими
  `EMERGENCY_LAND`/`DockNav`/failsafe.
* **Один маршрут на сессию CQB.** После `COMPLETE`/`TIMEOUT` маршрут не
  перестраивается на лету при обновлении той же цели; новый заход/комната
  требуют сброса сессии (снятие/повтор бита CQB в lease или выход из
  `AUTONOMOUS_SWARM`). Пары предполагаются по чётности `drone_id`
  (`(1,2)`, `(3,4)`, ...), а не по произвольному списку бортов.
