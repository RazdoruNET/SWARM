# SWARM Cinewhoop — Симуляция, обучение и перенос на реальное железо (SITL & Sim-to-Real)

> **Статус документа:** Simulation, Training & Sim-to-Real Specification v1.0  
> **Область применения:** роевая симуляция PyBullet (`sim/`), калибровка и обучение систем зрения (`server/`, `firmware/cam/`), стендовые испытания роя и регламент переноса параметров на реальный борт.  
> **Смежные документы:** [README.md](../README.md) — архитектура и протоколы; [HARDWARE_AND_SCHEMATICS.md](./HARDWARE_AND_SCHEMATICS.md) — силовая часть, питание 4S, распиновка; [sim/README.md](../sim/README.md) — запуск симулятора.  
> **Лицензия:** [LICENSE](./LICENSE) — только самооборона и личное некоммерческое использование; коммерческое и военное применение запрещены.

---

## 0. Назначение и границы контура SITL

Симулятор `sim/` — это **software-in-the-loop (SITL) цифровой двойник роя**:

- говорит **реальным бинарным UDP-протоколом** `shared/protocol.py` (и `shared/protocol.h` на борту), без каких-либо «симуляторных» шорткатов в сервере;
- эмулирует **полётный контроллер** (`firmware/fc`: PID/mixer, virtual bumper, failsafe FSM, autonomous_nav) и **ESP32-CAM** (`firmware/cam`: camera policy, JPEG chunking, onboard HSV detector, ESP-NOW beacons/relay);
- **не меняет** `server/`: сервер видит виртуальные борта как обычные UDP-клиенты.

Ключевой принцип отладки: **логика прошивки и координатора проверяется в симляторе, а физика, вибрации и задержки — параметризуются для последующей стендовой донастройки**.

---

## 1. Архитектура SITL-моделирования (Software-in-the-Loop)

### 1.1 Схема взаимодействия

```mermaid
flowchart LR
    subgraph SIM["sim/ — цифровой двойник роя"]
        RUN["sim_runner.py<br/>цикл 100 Гц, HUD, клавиши B/T/R/C, метрики CSV"]
        VD["virtual_drone.py<br/>VirtualDrone × N<br/>Отдельный FC ESP32-WROOM-DA + CAM ESP32-CAM<br/>Отдельный onboard магнитный ESP32 + сменный fiber payload<br/>PyBullet rigid body + PID/mixer<br/>5×VL53L1X rayTestBatch"]
        RAD["swarm_radio.py<br/>ESP-NOW 15 Гц, RSSI path-loss<br/>Mission/Beacon/Relay TTL=16"]
        MAZE["maze_builder.py<br/>labyrinth_1..3 / testing_arena<br/>комнаты, коридоры, цель"]
        BR["sim_net_bridge.py<br/>UDP-роутер 5602 → localhost:5610+i<br/>JPEG chunking 1400 Б"]
    end

    subgraph SH["shared/"]
        PROTO["protocol.py / protocol.h<br/>единый бинарный контракт<br/>magic, CRC16-CCITT, struct"]
    end

    subgraph SRV["server/"]
        NET["net_udp.py<br/>UDP 5600/5601/5602"]
        ASM["frame_assembler.py<br/>сборка JPEG"]
        VIS["vision_engine.py<br/>classic HSV/ArUco или YOLO"]
        COORD["swarm_coordinator.py<br/>PID, altitude layers, ToF safety"]
        HUD["hud_dashboard.py<br/>A/D/S/SPACE/R/L/N/1..9"]
    end

    RUN --> VD
    RUN --> RAD
    RUN --> MAZE
    VD <-->|"TelemetryPacket 50 Гц → 5601<br/>VideoChunkHeader 5600<br/>CamStatusPacket 1 Гц → 5601"| BR
    BR -->|"UDP"| NET
    NET -->|"ControlPacket 30 Гц → src_ip:5602"| BR
    BR -->|"по drone_id → 127.0.0.1:5610+i"| VD
    RAD -->|"SwarmRelayPacket → 5601 (relay)"| BR
    VD -.->|"SwarmBeaconPacket / SwarmMissionPacket<br/>ESP-NOW 2.4 ГГц (виртуальная среда)"| RAD
    PROTO --- VD
    PROTO --- RAD
    PROTO --- NET
    PROTO --- VIS
    PROTO --- COORD
    NET --> ASM --> VIS --> COORD --> HUD
```

### 1.2 Порты и пакетный контракт

| Направление | Порт | Пакет (`shared/protocol.py`) | Частота / размер | Примечание |
|---|---:|---|---|---|
| Борт → сервер | **UDP 5600** | `VideoChunkHeader` + payload | по FPS камеры, чанк ≤ 1400 Б | `SWARM_MAGIC_VIDEO`, CRC16 по заголовку+payload, `VIDEO_FLAG_KEYFRAME` каждый 30-й кадр |
| Борт → сервер | **UDP 5601** | `TelemetryPacket` | 50 Гц | состояние, углы, ToF×5, батарея, моторы, `link_age_ms` |
| Борт → сервер | **UDP 5601** | `CamStatusPacket` | 1 Гц | фактический FPS, `jpeg_quality`, кадр |
| Борт → сервер | **UDP 5601** | `SwarmRelayPacket` (relay) | ~5 Гц при relay | `SWARM_MAGIC_RELAY`, TTL-цепочка, payload ≤ 86 Б |
| Сервер → борт | **UDP 5602** | `ControlPacket` | 30 Гц (`SWARM_CONTROL_HZ`) | `drone_id`, flags (ARM/ANGLE_MODE/ALT_HOLD/ESTOP/LOCAL_GUIDE/TARGET_FOUND), roll/pitch/yaw/throttle |
| Сервер → борт | **UDP 5602** | `CamConfigPacket` | ~2 с / изменение | FPS, JPEG quality, VGA/QVGA |
| Сервер → борт | **UDP 5602** | `MissionTargetPacket` | ~2 с | HSV-пороги, min/max area, `min_confidence`, физическая ширина цели |
| Сервер → борт | **UDP 5602** | `SwarmMissionPacket` | 5 Гц (моделируется) | целевые параметры роя для ESP-NOW |
| Борт ↔ борт | ESP-NOW 2.4 ГГц | `SwarmBeaconPacket` (32 Б) | 15 Гц (66 мс) | `vel_cms`, `yaw_cdeg`, `altitude_mm`, `battery_mv`, `dist_to_target_mm` |
| Борт ↔ борт | ESP-NOW 2.4 ГГц | `SwarmMissionPacket` | 5 Гц (200 мс) | `target_rel_cm`, `altitude_layer_mm`, `rssi_dbm`, `confidence` |

**Важный нюанс местной маршрутизации:** все виртуальные дроны живут на `127.0.0.1`, и сервер отправляет `ControlPacket` на `<source IP>:5602`. Поэтому `sim_net_bridge.py` поднимает роутер на `127.0.0.1:5602` (`bind_ip`) и перенаправляет каждый датаграм по `drone_id` в отдельный сокет дрона на `127.0.0.1:5610 + drone_id - 1` (по умолчанию `--local-base-port 5610`). Этот же сокет отправляет видео/телеметрию. Сервер шлёт пакеты с 16-байтовым HMAC-тегом (`SWARM_AUTH_KEY`, по умолчанию совпадает с `DEFAULT_AUTH_KEY` из `shared/protocol.py`), который `sim_net_bridge.py` проверяет так же, как прошивка.

### 1.3 Физическая модель дрона в PyBullet

Дрон — составное твёрдое тело (`createMultiBody`): центральный корпус-бокс и **4 защитных дакта** (цилиндры) в X-квадроконфигурации.

| Параметр | Значение в коде | Источник |
|---|---|---|
| Масса | **0.42 кг (420 г)** базовая; в гонках/нагрузке **0.42–0.70 кг** | `VirtualDrone(..., mass=...)`, `set_mass()` |
| Тензор инерции | из STL-рамы (`frame_model.py`): `~diag(0.00040, 0.00042, 0.00078) кг·м²` при 420 г, масштабируется при изменении массы | `frame_model.frame_inertia_diagonal(mass)` |
| Геометрия | **по загруженным STL `3d_models/1..4.stl`**: рама 180×180×24 мм, дакты `r≈0.0424 м`, `h=0.024 м`, центры моторов `±0.0471 / ±0.0481 м`, центральный отсек `~0.077×0.068×0.040 м` | `frame_model.FRAME`, `_create_body()` |
| Упругие коллизии (TPU-дакты/стены) | `restitution = 0.45`, `lateralFriction = 0.55` | `changeDynamics` |
| Демпфирование | `linearDamping = 0.16`, `angularDamping = 0.35` | `changeDynamics` |
| Шаг физики | `PHYSICS_DT = 1/100 с`, `numSolverIterations = 50`, гравитация `9.81 м/с²` | `sim_runner.py` |
| Аэродинамика | сопротивление относительно воздушной массы (`v - wind`): `F_drag = -(0.058·|v_rel| + 0.12)·v_xy`, `-(0.058·|v_rel| + 1.0)·v_z`; порывы дают возмущающий момент | `step_control()` |
| Тяга | фиксированная по железу: `T_i = (2·m_base·g/4)·motor_i/1000`; при 420 г моторы 500 → висение; для тяжёлой массы автомат altitude hold добавляет газ | `step_control()`, `_hover_throttle_ff()` |
| Разгон моторов | апериодическое звено `τ = 0.05 с` (активны), `0.08 с` (останов) | `step_control()` |
| Плечи момента | `arm_roll = 0.0481 м`, `arm_pitch = 0.0471 м`, `yaw_arm = 0.020 м` | `__init__()` |
| Погода | детерминированная `WeatherState` (`sim/weather.py`) для outdoor/parking: ветер/порывы/дождь/видимость; в помещениях `calm` | `weather_for_scene()`, `VirtualDrone.set_weather()` |
| Батарейная модель (симулятор) | **2S-модель**: `pack_mv = 6600 + 1800·frac − min(350, I·30)`; `BATTERY_FULL_MV = 8400`, `BATTERY_CRITICAL_MV = 6000`, ёмкость 850 мА·ч | `__init__()`, `step_control()` |

> ⚠️ **Расхождение с железом:** в симуляторе заложена 2S-батарея (`6600…8400 мВ`), а по [HARDWARE_AND_SCHEMATICS.md](./HARDWARE_AND_SCHEMATICS.md) реальный борт — **4S LiPo (14.8 В номинал, 16.8 В max, 13.2 В минимум под нагрузкой)**. Для корректного Sim-to-Real порог критического разряда в прошивке должен быть **13200 мВ** (3.3 В/банку), предупреждение — **14000 мВ**. Подробнее — раздел 4.

#### 1.3.1 Пять лазерных дальномеров VL53L1X

`update_tof()` пускает 5 лучей через `p.rayTestBatch`:

| Канал | Индекс | Начало луча | Направление | Максимум |
|---|---:|---|---|---:|
| DOWN | 0 | центр корпуса | `−up` | 1300 мм |
| FRONT | 1 | `+0.140 м` вперёд | `+forward` | 1300 мм |
| LEFT | 2 | `+0.140 м` влево | `+left` | 1300 мм |
| RIGHT | 3 | `−0.140 м` влево (вправо) | `−left` | 1300 мм |
| REAR | 4 | `−0.140 м` вперёд | `−forward` | 1300 мм |

- Период обновления: `TOF_UPDATE_PERIOD_S = 0.02 с` (20 мс, timing budget VL53L1X = 20 мс, 50 Гц).
- Дальность: `TOF_MAX_RANGE_M = 1.3 м` — соответствует `VL53L1X::Short` в `firmware/fc/src/tof_array.cpp` (README: Short Distance до 1.3–2 м).
- Шум: гауссов **σ = 6.0 мм** (`TOF_NOISE_SIGMA_MM`), затем значение зажимается в `[20, 1300] мм`. Инженерный разброс **≈ ±10 мм** соответствует доверительному интервалу ~1.65σ (около 90 % отсчётов); при необходимости «жёсткого» ±10 мм можно выставить `TOF_NOISE_SIGMA_MM ≈ 10/1.65 ≈ 6` или уменьшить до 4–5 мм для более чистого сценария.
- Нет попадания / дальше 1.3 м → `SWARM_TOF_NONE = 0xFFFF`.

#### 1.3.2 Бортовая камера OV2640

`render_fpv(width, height, renderer)` реализует FPV-камеру через `p.getCameraImage`:

- Камера вынесена вперёд на `0.085 м` и вверх на `0.015 м` от центра корпуса.
- **Наклон вверх `CAMERA_TILT_DEG = 15.0°`** относительно корпуса (поворот в плоскости XY вокруг левой оси).
- Вертикальный FOV `CAMERA_VFOV_DEG = 52°`, near/far `0.03 / 45.0 м`.
- Разрешения: **QVGA 320×240** (`CAM_FRAME_SIZE_QVGA = 0`) или **VGA 640×480** (`CAM_FRAME_SIZE_VGA = 1`).
- Политика камеры (`effective_cam_config()`):
  - `AUTONOMOUS_SWARM` / `--standalone`: **15 FPS, JPEG quality 12, QVGA**;
  - если сервер прислал `CamConfigPacket`: берутся его FPS/quality/size (трекинг — 28 FPS, quality 12, VGA; поиск — 7 FPS, quality 18, VGA);
  - по умолчанию без команд: 7 FPS, quality 18, VGA.
- Конвертация качества: ESP32 `jpeg_quality` инвертирован относительно OpenCV → `cv_quality = clamp(100 − 1.5·q, 10, 95)`.
- Эмуляция бортового детектора (`detect_target_hsv`) повторяет `edge_cv.cpp`: даунсэмпл в 2 раза, HSV-маска, морфология 3×3, поиск контуров, `confidence = 0.35 + 0.65·fill`, дистанция по ширине bbox с фокусом `500 px` (VGA) / `250 px` (QVGA).

### 1.4 Развёртывание и запуск стенда

#### 1.4.1 Установка (macOS)

```bash
cd sim
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
# NumPy/OpenCV ставим ДО PyBullet — иначе getCameraImage будет медленным
pip install numpy opencv-python
pip install -r requirements.txt
```

Если sdist PyBullet падает на новых Xcode SDK (`zutil.c: fdopen`), используйте автоматический обход:

```bash
chmod +x ../tools/install_macos.sh && ../tools/install_macos.sh
```

Проверка, что PyBullet собран с NumPy-буферами:

```bash
python -c "import pybullet as p; c=p.connect(p.DIRECT); print('NumPyEnabled:', p.isNumpyEnabled()); p.disconnect(c)"
```

Сервер (второй терминал):

```bash
cd server
pip install -r requirements.txt   # numpy, opencv-python, ultralytics (для YOLO)
python main.py                    # classic HSV по умолчанию; HUD включается, если есть GUI
```

#### 1.4.2 Одиночный полёт (1 дрон)

```bash
# Терминал 1
cd server && python main.py

# Терминал 2
cd sim && source .venv/bin/activate
python sim_runner.py --drones 1 --maze testing_arena
```

В окне PyBullet нажмите `A` в HUD сервера (arm all) — после ~10 подтверждающих пакетов (`ARM_PACKETS_REQUIRED = 10`) борт перейдёт в `SERVER_GUIDED`.

#### 1.4.3 Рой из 3–5 дронов и генерация лабиринтов

```bash
# 3 дрона в лабиринте 7×7
python sim_runner.py --drones 3 --maze labyrinth_1

# 5 дронов в лабиринте 9×7
python sim_runner.py --drones 5 --maze labyrinth_2

# Воспроизводимый случайный лабиринт по seed
python sim_runner.py --drones 4 --maze seed:42

# Без сервера: борта сразу в AUTONOMOUS_SWARM (проверка бортовой автономии)
python sim_runner.py --drones 3 --maze labyrinth_1 --standalone

# Headless/CI: без окна, 20 секунд
python sim_runner.py --drones 3 --maze labyrinth_1 --headless --duration 20 --standalone

# Логирование метрик 1 Гц в CSV (60 секунд, без видео для скорости)
python sim_runner.py --drones 3 --maze labyrinth_1 --headless --duration 60 \
    --no-video --csv-log metrics.csv
```

Пресеты лабиринтов (`maze_builder.py`):

| Пресет | Сетка (cols×rows) | Seed | Комнаты 2×2 | Braid | Ширина коридора |
|---|---|---:|---|---:|---:|
| `labyrinth_1` | 7×7 | 7 | 2 | 0.00 | 1.54 м |
| `labyrinth_2` | 9×7 | 23 | 3 | 0.08 | 1.54 м |
| `labyrinth_3` | 7×9 | 41 | 2 | 0.05 | 1.54 м |
| `testing_arena` | 5×5 | 3 | 1 | 0.18 | 1.54 м |

Ширина коридора = `cell_size − wall_thickness = 1.7 − 0.16 = 1.54 м`; высота стен 2.4 м; цель — красный куб 100 мм на высоте 0.55 м в самой дальней комнате; спавн роя — в стартовой комнате с шагом 0.52 м.

Полезные флаги `sim_runner.py`:

| Флаг | Назначение |
|---|---|
| `--drones N` | 1…5 виртуальных бортов |
| `--maze NAME` | `labyrinth_1..3`, `testing_arena`, `seed:N` |
| `--maze-seed N` | Переопределить seed пресета |
| `--standalone` | Не ждать сервер, сразу `AUTONOMOUS_SWARM` |
| `--strict-failsafe` | Включить полный 2-секундный failsafe с посадкой при потере и сервера, и ESP-NOW |
| `--espnow-range M` | Радиус ESP-NOW, м (по умолчанию 8.0) |
| `--ir-range M` | Радиус ИК-резерва, м (по умолчанию 5.0) |
| `--no-ir-fallback` | Отключить автоматический ИК-резерв |
| `--rf-jam-at S` | Начать подавление 2.4 ГГц в момент S от старта |
| `--rf-jam-duration S` | Длительность подавления, с (0 — до конца) |
| `--target-pos x,y,z` | Поставить цель в заданную точку для теста |
| `--no-video` | Отключить рендер/JPEG (только отладка логики) |
| `--headless` | `DIRECT`-режим без окна (клавиши недоступны) |
| `--duration S` | Автоостановка через S секунд |
| `--csv-log FILE` | CSV-метрки 1 Гц на борт |

#### 1.4.4 Горячие клавиши отладки

**Окно PyBullet (`sim_runner.py`):**

| Клавиша | Действие |
|---|---|
| **B** | Toggle blackhole: дропать входящие `ControlPacket` (борта уходят в `AUTONOMOUS_SWARM` через 200 мс) |
| **J** | Toggle подавление радиодиапазона 2.4 ГГц (ESP-NOW замолкает → включается ИК-резерв) |
| **T** | Перенести цель в случайную комнату/коридор, сбросить метрики обнаружения |
| **R** | Респавн роя в стартовой комнате, сброс метрик |
| **C** | Переключить observer-камеру между дронами |
| **Q / ESC** | Выход |

**HUD сервера (`hud_dashboard.py`):** `A` — arm all, `D` — disarm all, `S` — toggle selected, `SPACE` — E-stop, `R` — force autonomous, `L` — land, `N` — следующий борт, `1..9` — выбор борта, `Q` — выход.

Визуализация отладки: лучи ToF зелёные, **красные при срабатывании виртуального бампера (< 450 мм)**; консоль раз в секунду печатает `tof`, `fps`, `ping`, `batt`, `ESPNOW tx/relay/hops`, `IR active/tx/rx`, в HUD — состояние и скорость.

---

## 2. Методика калибровки и обучения систем зрения (Server YOLO + Edge CV)

Система зрения двухуровневая:

1. **Сервер (`server/vision_engine.py`)** — основной трекер: `classic` (HSV/ArUco) или `yolo` (YOLOv8n / YOLO11n); получает VGA/JPEG, отдаёт `err_x/err_y`, bbox, confidence, distance.
2. **Борт (`firmware/cam/src/edge_cv.cpp`)** — резервный детектор на ESP32-CAM по `MissionTargetPacket`; работает на QVGA RGB565 в PSRAM, нужен при обрыве связи с сервером. При `target_type = TARGET_TYPE_CNN_FLAG (4)` кандидаты дополнительно проверяются маленькой CNN (`edge_cnn.cpp`), при `target_type = TARGET_TYPE_WEAPON_SHAPE (5)` включается скользящее окно 16×16 с CNN силуэта оружия (`weapon_cnn.cpp`), иначе используется прежний HSV-путь.

### 2.1 Сбор синтетического датасета из 3D-сцен

Встроенный рендер `sim` уже даёт всё для автоматической разметки: сцену лабиринта, RGB-кадр `getCameraImage`, матрицы `view/projection` и `maze.target_id` (тело цели).

**Идея:** прогонять сцену headless, рендерить кадр с случайной позы дрона и вычислять bbox цели двумя способами:

- **быстрый (без окклюзии):** проекция 8 углов куба цели в пиксели через `proj @ view`;
- **точный (с перекрытиями):** рендер с segmentation mask и взятие bbox по пикселям, принадлежащим `maze.target_id` (корректно учитывает колонны/ящики/стены).

Ниже — компактный генератор (сохраните, например, в `tools/gen_synthetic_dataset.py`). Он использует те же константы камеры, что `virtual_drone.py` (`15°` наклон, `52°` VFOV), и варьирует освещение/наклон:

```python
"""Генератор YOLO-датасета из сцен sim (headless)."""
import math, random, sys
from pathlib import Path
import numpy as np
import pybullet as p
import cv2

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "sim", ROOT / "shared"):
    sys.path.insert(0, str(path))
from maze_builder import MazeBuilder
from virtual_drone import VirtualDrone, qrot

W, H = 640, 480
FPS = 120          # кадров на сцену
SCENES = 40        # число случайных сцен/лабиринтов
OUT = Path("dataset")
for s in ("images/train", "images/val", "labels/train", "labels/val"):
    (OUT / s).mkdir(parents=True, exist_ok=True)


def project_point(pt, view, proj, w, h):
    """Мировая точка -> (u, v) пиксели. Матрицы PyBullet column-major."""
    V = np.array(view, dtype=float).reshape(4, 4, order="F")
    P = np.array(proj, dtype=float).reshape(4, 4, order="F")
    clip = P @ V @ np.array([pt[0], pt[1], pt[2], 1.0])
    if clip[3] <= 1e-6:
        return None
    ndc = clip[:3] / clip[3]
    u = (ndc[0] * 0.5 + 0.5) * w
    v = (1.0 - (ndc[1] * 0.5 + 0.5)) * h
    return u, v


def bbox_from_projection(target_pos, size, cam_pos, cam_dir, up, w, h, vfov=52.0):
    view = p.computeViewMatrix(cam_pos, [cam_pos[i] + cam_dir[i] for i in range(3)], up)
    proj = p.computeProjectionMatrixFOV(vfov, w / h, 0.03, 45.0)
    half = size * 0.5
    pts = []
    for dx in (-half, half):
        for dy in (-half, half):
            for dz in (-half, half):
                pt = (target_pos[0] + dx, target_pos[1] + dy, target_pos[2] + dz)
                uv = project_point(pt, view, proj, w, h)
                if uv is not None:
                    pts.append(uv)
    if len(pts) < 2:
        return None
    xs = [q[0] for q in pts]; ys = [q[1] for q in pts]
    x1, x2 = max(0.0, min(xs)), min(float(w), max(xs))
    y1, y2 = max(0.0, min(ys)), min(float(h), max(ys))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2 - x1, y2 - y1


def main():
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    rng = random.Random(1234)
    idx = 0
    for scene in range(SCENES):
        maze = MazeBuilder(cid).build(f"seed:{1000 + scene}")
        target_pos = maze.target_position()
        target_size = 0.10
        tid = maze.target_id
        for _ in range(FPS):
            # Случайная точка наблюдения в радиусе 1.5–4 м от цели, на высоте 0.25–1.4 м
            ang = rng.uniform(-math.pi, math.pi)
            dist = rng.uniform(1.5, 4.0)
            cam_pos = [target_pos[0] + dist * math.cos(ang),
                       target_pos[1] + dist * math.sin(ang),
                       rng.uniform(0.25, 1.4)]
            look_at = [target_pos[0] + rng.uniform(-0.3, 0.3),
                       target_pos[1] + rng.uniform(-0.3, 0.3),
                       target_pos[2] + rng.uniform(-0.1, 0.1)]
            dirv = np.array(look_at) - np.array(cam_pos)
            dirv /= np.linalg.norm(dirv)
            up = [0.0, 0.0, 1.0]
            view = p.computeViewMatrix(cam_pos, look_at, up)
            vfov = 52.0
            proj = p.computeProjectionMatrixFOV(vfov, W / H, 0.03, 45.0)
            # Случайное освещение: направление + цвет/яркость
            light_dir = [rng.uniform(-1, 1), rng.uniform(-1, 1), -rng.uniform(0.4, 1.0)]
            lum = rng.uniform(0.55, 1.0)
            img = p.getCameraImage(
                W, H, view, proj, shadow=1,
                lightDirection=light_dir,
                lightColor=(lum, lum, lum),
                lightDistance=rng.uniform(6.0, 25.0),
                renderer=p.ER_TINY_RENDERER,
                flags=p.ER_NO_SEGMENTATION_MASK,
                physicsClientId=cid,
            )
            rgb = np.asarray(img[2], dtype=np.uint8).reshape(H, W, 4)[:, :, :3]
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            box = bbox_from_projection(
                target_pos, target_size, cam_pos, dirv, up, W, H, vfov)
            if box is None:
                continue
            x, y, bw, bh = box
            # YOLO: class cx cy w h, нормализовано
            cx, cy = (x + bw / 2) / W, (y + bh / 2) / H
            split = "train" if (idx % 10) != 0 else "val"
            name = f"{scene:04d}_{idx:06d}"
            cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), bgr)
            with open(OUT / "labels" / split / f"{name}.txt", "w") as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {bw / W:.6f} {bh / H:.6f}\n")
            idx += 1
    print(f"Готово: {idx} размеченных кадров")
    p.disconnect(cid)


if __name__ == "__main__":
    main()
```

**Что варьировать для покрытия домена:**

| Фактор | Диапазон | Зачем |
|---|---|---|
| Освещение | `lightDirection`, `lightColor` 0.55…1.0, `lightDistance` 6…25 м | устойчивость к теням и бликам на дактах/стенах |
| Наклон камеры | `15°–20°` | камера реального дрона может быть наклонена вверх сильнее; компенсирует изменение pitch при разгоне/висении |
| Дистанция | 1.5–4.0 м (и 0.5–1.2 м для крупного плана) | разные масштабы bbox |
| Перекрытия | точки у колонн/ящиков и в коридорах (corridor crates) | частичная окклюзия и обрезанные края кадра |
| Ракурсы | азимут 0…360°, высота 0.25–1.4 м | произвольное положение роя в коридорах |
| Фон | все пресеты + `seed:N` | исключить переобучение на один лабиринт |

**Рекомендуемые объёмы:** ≥ 8–15 тыс. кадров (соотношение train/val ≈ 9:1), из них ≥ 20 % с частичным перекрытием; синтетика хорошо переносится на схожий красный куб, но добавьте 5–10 % реальных кадров с камеры ESP32-CAM для закрытия разрыва «рендер → объектив/JPEG».

Структура датасета:

```text
dataset/
├── images/{train,val}/*.jpg
├── labels/{train,val}/*.txt      # 0 cx cy w h (нормализовано)
└── data.yaml
```

`dataset/data.yaml`:

```yaml
path: ../dataset
train: images/train
val: images/val
names:
  0: target
```

### 2.2 Дообучение YOLO для `server`

Целевая модель — лёгкая nano-версия (**YOLOv8n** или **YOLO11n**), вход 640 (можно 320 для ускорения), класс 0 — цель.

#### Шаги

1. Установите зависимости (уже в `server/requirements.txt`):

```bash
pip install "ultralytics>=8.2.0"
```

2. Обучите с нуля/дообучите предобученный nano:

```bash
# YOLOv8n
yolo detect train model=yolov8n.pt data=dataset/data.yaml \
  imgsz=640 epochs=100 batch=16 device=0 patience=20 \
  project=runs/target_v8n name=synthetic_v1

# YOLO11n
yolo detect train model=yolo11n.pt data=dataset/data.yaml \
  imgsz=640 epochs=100 batch=16 device=0 patience=20 \
  project=runs/target_11n name=synthetic_v1
```

3. Валидация и метрики:

```bash
yolo detect val model=runs/target_v8n/synthetic_v1/weights/best.pt \
  data=dataset/data.yaml imgsz=640 conf=0.35
```

Целевые показатели для синтетики: `mAP50 ≥ 0.90`, `mAP50-95 ≥ 0.70`, отсутствие ложных срабатываний на колоннах/ящиках (проверить вручную на val-кадрах).

4. Экспорт весов в репозиторий/каталог моделей:

```bash
mkdir -p models
cp runs/target_v8n/synthetic_v1/weights/best.pt models/target_yolov8n.pt

# Опционально ONNX / TensorRT для снижения задержки
yolo export model=models/target_yolov8n.pt format=onnx opset=12 imgsz=640
```

5. Подключение на сервере. `vision_engine.py` читает модель и параметры из `config.py` через переменные окружения:

```bash
# Режим YOLO (через env)
SWARM_VISION_MODE=yolo \
SWARM_YOLO_MODEL=models/target_yolov8n.pt \
SWARM_YOLO_CONF=0.35 \
SWARM_YOLO_IMGSZ=640 \
SWARM_YOLO_DEVICE=auto \
python main.py

# Либо CLI-флагом
python main.py --mode yolo
```

Полезные env-переменные (`server/config.py`):

| Переменная | Значение по умолчанию | Назначение |
|---|---|---|
| `SWARM_VISION_MODE` | `classic` | `classic` или `yolo` |
| `SWARM_YOLO_MODEL` | `yolov8n.pt` | путь к весам |
| `SWARM_YOLO_CONF` | `0.35` | порог confidence |
| `SWARM_YOLO_IMGSZ` | `640` | размер инференса (320 ускоряет ~2–3×) |
| `SWARM_YOLO_DEVICE` | `auto` | `auto` / `cpu` / `cuda:0` |
| `SWARM_TARGET_MIN_CONF` | `35` | порог для `MissionTargetPacket` (бортовой детектор) |
| `SWARM_TARGET_TYPE` | `hsv` | `hsv` или `cnn_flag` (бортовая CNN-верификация; дефолты HSV — белая маска) |

6. Проверка скорости инференса. Требование — **< 15 мс на кадр** (≥ 66 FPS теоретически, с учётом сборки JPEG и накладных расходов — стабильные ≥ 25–30 FPS обработки).

```bash
python - <<'PY'
import time, numpy as np
from ultralytics import YOLO
m = YOLO("models/target_yolov8n.pt")
img = np.zeros((480, 640, 3), dtype=np.uint8)
for _ in range(10):           # прогрев
    m.predict(img, imgsz=640, conf=0.35, verbose=False)
t0 = time.perf_counter()
N = 100
for _ in range(N):
    m.predict(img, imgsz=640, conf=0.35, verbose=False)
ms = (time.perf_counter() - t0) * 1000 / N
print(f"avg latency = {ms:.2f} ms, theoretical FPS = {1000/ms:.1f}")
PY
```

Интерпретация:

- **GPU (CUDA/MPS)** — обычно 5–12 мс при `imgsz=640`, 3–6 мс при `imgsz=320`; соответствует требованию `< 15 мс`.
- **CPU** — 25–70 мс; для выполнения SLA используйте `imgsz=320`, ONNX/OpenVINO или GPU.
- Реальная сквозная задержка = сборка UDP-чанков + декод JPEG + инференс + расчёт `ControlPacket`; ориентир для петли управления — `≤ 40–50 мс` суммарно при `SWARM_CONTROL_HZ=30`.

> **Замечание по задержке:** сервер уже использует один воркер для YOLO (`FrameProcessor(max_workers=1)`) и отбрасывает устаревшие кадры по каждому борту — это правильная политика «всегда последний кадр».

### 2.3 Калибровка бортового детектора (`edge_cv.cpp`, ESP32-CAM)

Бортовой детектор получает параметры из `MissionTargetPacket` (те же, что сервер шлёт по умолчанию), применяет их к `EdgeCvParams`. Если связь с сервером пропала, дрон продолжает использовать последние принятые параметры (а при `AUTONOMOUS_SWARM` — тот же `mission`, что пришёл ранее).

#### Как работает детектор

- Вход: RGB565 QVGA **320×240** (high byte first), в PSRAM.
- Прореживание `kStride = 2` → рабочая сетка **160×120**; одна ячейка = 4 пикселя.
- Для каждой ячейки: `rgb565ToHsv` → `pixelMatches` (HSV-диапазон; при `h_min > h_max` — wrap-around, например красный `160..179 + 0..10`).
- Связные компоненты BFS по 4-связности; площадь в исходных пикселях `area_px = count * 4`.
- Фильтр площади: `min_area_px ≤ area_px ≤ max_area_px`.
- `confidence = fill_percent = count/bbox_cells * 100` (0…100), отбрасывание при `confidence < min_confidence`.
- Выбор лучшего компонента: `score = area_px * (confidence + 1)`.
- Дистанция: `dist_mm = clamp(target_width_mm * 250 / bbox_w, 100, 10000)` (фокус QVGA = 250 px).

#### Бортовая CNN-верификация белого флага (`edge_cnn.cpp`, `TARGET_TYPE_CNN_FLAG`)

При `target_type == 4` (`SWARM_TARGET_TYPE=cnn_flag` на сервере; окно HSV по умолчанию — ахроматическая маска `H 0..179, S 0..35, V 150..255`) каждый прошедший фильтры bbox вырезается с паддингом 25%, приводится к `16×16` grayscale (`(77R + 150G + 29B) >> 8`, билинейная выборка) и оценивается CNN:

- вход `16×16×1`, per-pixel нормализация (`mean/std` из весов);
- `conv3x3` 1→8 + ReLU + maxpool 2 → `8×8×8`;
- `conv3x3` 8→16 + ReLU + maxpool 2 → `4×4×16`;
- dense `256→1` + sigmoid; порог `EDGE_CNN_THRESHOLD`, веса — в `firmware/cam/include/edge_cnn_data.h`.

Кандидат отбрасывается при `prob < EDGE_CNN_THRESHOLD`; лучший выбирается по `prob`, `confidence = round(prob*100)`. **Веса и активации — int8**, накопление — int32, межслойное масштабирование — fixed-point multiplier/shift; float остаётся только на входе/выходе. Workspace (`kTinyCnnWorkBytes ≈ 2.5 КБ`) выделяется один раз в PSRAM с fallback на внутреннюю кучу. Экспортёр `tools/export_cnn_to_firmware.py` считает калибровочные scale, квантует веса/биасы и на хосте сверяет int8-инференс с float-эталоном (для white-flag max err ≈ 0.039, для weapon ≈ 0.016). Если `edge_cnn_data.h`/память недоступны, `EdgeCv` автоматически возвращается к HSV-скорингу.

Обучение и экспорт:

```bash
cd sim
python train_cnn_vision.py --samples 1200 --epochs 40 --dataset /tmp/flag_crops.npz
cd ../tools
python export_cnn_to_firmware.py   # пишет int8 edge_cnn_data.h + хост-сверка C++/numpy
```

#### Бортовая CNN силуэта оружия (`weapon_cnn.cpp`, `TARGET_TYPE_WEAPON_SHAPE`)

Оружие не имеет цветового признака, поэтому HSV-путь для него отключён и вместо него работает то же скользящее окно 16×16, что и на сервере (`VisionEngine._detect_weapon_shape`): кадр QVGA RGB565 → grayscale **160×120** → масштабы **16×16 (весь кадр) / 32×24 / 64×48 / 96×72** → окно нормализуется zero-mean/unit-variance уже внутри `WeaponCnn::scoreGray` (поэтому цвет и яркость не влияют) → та же архитектура `conv3×3 1→8 → pool → conv3×3 8→16 → pool → dense 256→1 → sigmoid`, порог `max(WEAPON_CNN_THRESHOLD, min(0.95, min_confidence/100))` (как на сервере). Уровень 16×16 классифицирует сцену «вооружён/не угроза» и служит гейтом: более крупные масштабы дают bbox только если гейт прошёл, поэтому мирные/сдающиеся люди не вызывают ложных срабатываний скользящего окна.

Стоимость: один инференс — ≈90k int8 MAC + int32 аккумуляция и fixed-point requantization (точный бюджет времени зависит от платы и требует замера на ESP32-CAM), поэтому полный проход (39 окон, шаг = пол-окна) идёт **инкрементально**: за один кадр в пределах `CAM_WEAPON_SCAN_BUDGET_MS` (40 мс) оценивается 2–3 окна, base- и level-буферы перестраиваются один раз на масштаб за проход. Полный проход ≈1,5–2 с, результат держится `CAM_WEAPON_RESULT_TTL_MS` (1800 мс). Плоские окна (`var < 1`) пропускаются — они нормализуются в нули, которые CNN ошибочно оценивает как оружие (та же защита есть и на сервере). Найденный bbox/центр/дистанция публикуются как обычный `EdgeDetection` → уходят в `MissionTargetPacket`-логику локального наведения FC и в LED-тревогу CAM.

Веса int8: `cd tools && python export_cnn_to_firmware.py --kind weapon` (пишет `firmware/cam/include/weapon_cnn_data.h` и сверяет int8 `WeaponCnn::scoreGray` с float-эталоном).

#### LED-тревога CAM (`main.cpp`, `CAM_LED_GPIO 33`)

Встроенный красный светодиод CAM (GPIO33, active-low) мигает **~4 Гц**, а белая вспышка (GPIO4, active-high) стробится импульсами `CAM_FLASH_ALERT_STROBE_MS` (50 мс) каждые `CAM_FLASH_ALERT_PERIOD_MS` (250 мс), когда борт «видит цель» в любом режиме. Вспышка мощная, поэтому она именно стробится (20 % скважности), а не горит постоянно — так импульс виден издалека и не просаживает питание CAM:

- сервер прислал `CTRL_FLAG_TARGET_FOUND` в `ControlPacket` (флаг теперь стоит во всех фазах, включая `DISARMED`/`ARMING`/`LANDING`, а не только `ARMED`);
- сервер прислал `TARGET_CFG_FLAG_TARGET_ALERT` в `MissionTargetPacket` (живёт и в `force_autonomous`, где `ControlPacket` не отправляется);
- собственный `EdgeCv` в автономном режиме нашёл цель (`g_detection.found`, свежесть `CAM_TARGET_ALERT_HOLD_MS` = 700 мс);
- сосед по ESP-NOW маяку видит цель (`BEACON_FLAG_TARGET_FOUND`).

Приоритет индикации: авария `EMERGENCY/FS/ERROR` (10 Гц) → тревога цели (4 Гц) → нет Wi-Fi (5 Гц) → есть связь с сервером (постоянно) → автономная группа (1 Гц) → выключен. В `[LINK]`-логе CAM печатается `alert=0/1` — по нему удобно проверять цепочку без наблюдения за светодиодом.

**Дефолты прошивки (`edge_cv.h`):**

| Параметр | Default | Сервер (`config.py`) Default |
|---|---:|---:|
| `h_min / h_max` | 0 / 15 | 0 / 15 |
| `s_min / s_max` | 120 / 255 | 120 / 255 |
| `v_min / v_max` | 80 / 255 | 80 / 255 |
| `min_area_px` | **40** | **80** |
| `max_area_px` | 30720 | 30720 |
| `min_confidence` | **30** | **35** |
| `target_width_mm` | 100 | 100 |

> **Важно:** при потере связи борт использует последние параметры, пришедшие в `MissionTargetPacket`, поэтому калибровку удобнее выполнять через env-переменные сервера (`SWARM_TARGET_*`) — они автоматически попадут в пакет и на борт.

#### Методика подбора HSV в симуляторе

Сцена `sim` рендерит цель `TARGET_RGBA = (1.0, 0.07, 0.03)` — насыщенный красно-оранжевый куб, но под разным светом его HSV в OpenCV-шкале смещается. Рекомендуемый процесс:

1. **Снять распределение цвета.** Запустите симулятор в `--standalone --no-video` нельзя (нужен рендер для детектора), поэтому используйте обычный запуск одиночного дрона с целью в поле зрения:

```bash
python sim_runner.py --drones 1 --maze testing_arena --standalone \
    --target-pos 0,0,0.55 --csv-log calib.csv
```

2. **Собрать статистику HSV по пикселям цели.** Добавьте в тестовый скрипт (или временный print в `detect_target_hsv`) выборку `hsv` по маске/bbox и посчитайте перцентили `H`, `S`, `V` при 4–5 уровнях освещения (меняйте `lightColor` в рендере). Практичный коридор для красного куба в сцене:

| Канал | Стартовый диапазон | Комментарий |
|---|---|---|
| `H` | `0–12` (или wrap `170–179` + `0–12`) | красно-оранжевый; при тёплом свете уходит к оранжевому (до ~18) |
| `S` | `110–255` | низкая насыщенность — серые стены/ящики, должны отсекаться |
| `V` | `70–255` | тень снижает V; слишком низкий порог ловит тёмные углы |

3. **Проверка в симуляторе через env-переменные** (сервер применит их и к борту):

```bash
SWARM_TARGET_H_MIN=0 SWARM_TARGET_H_MAX=12 \
SWARM_TARGET_S_MIN=110 SWARM_TARGET_V_MIN=70 \
SWARM_TARGET_MIN_AREA=40 SWARM_TARGET_MAX_AREA=30720 \
SWARM_TARGET_MIN_CONF=30 \
python server/main.py
```

4. **Подбор площади и confidence на QVGA.** При 320×240 цель 100 мм на дистанции:
   - 3 м: ширина bbox ≈ `250 * 100 / 3000 ≈ 8 px` → площадь ≈ 64 px²;
   - 1.5 м: ≈ 17 px → ~280 px²;
   - 0.5 м: ≈ 50 px → ~2500 px².
   
   `min_area_px = 40` (дефолт прошивки) позволяет видеть цель с ~3.5–4 м, но повышает риск ложных срабатываний на мелких бликах; `70–90` (как на сервере, 80) уменьшает ложные, но сокращает дальность. `max_area_px = 30720` покрывает весь кадр (320×240 = 76800, но после фильтра 2×2 максимальная площадь компонента ~30720 при downsampled-сетке 160×120×4 = 76800; порог защищает от заливки всего кадра). `min_confidence = 30–35 %` отсекает рваные контуры; для частично перекрытой цели допускайте 25–30 %, для чистых коридоров — 40–50 %.

5. **Критерий приёмки без сервера (fallback):**
   - прогон `--standalone --headless --duration 60` на `labyrinth_1` с целью в поле зрения: захват цели в центре кадра (`|err_x| < 0.25`, `|err_y| < 0.35`) устойчиво ≥ 80 % времени после обнаружения;
   - на 100 м пути — **0 ложных захватов** стен/колонн (проверяется по `det_found` вне направления на цель);
   - при реальном обрыве связи `B`: борт не теряет цель после ухода в `AUTONOMOUS_SWARM`.

---

## 3. Сценарии стресс-тестирования и отладки роя

Общие команды запуска и CSV-лог (колонки: `t_s, drone_id, state, x, y, z, roll_deg, pitch_deg, yaw_deg, speed_mps, wall_touches, ping_ms, fps, battery_mv, det_found, det_dist_mm, tof_front, tof_left, tof_right, tof_rear, tof_down, target_onboard_s, target_server_s`).

### 3.1 Сценарий 1 — «Виртуальный бампер» и скоростное прохождение коридоров

**Что проверяем:** формула отталкивания не приводит к раскачке, дрон проходит коридор 1.54 м и повороты на скорости без ударов.

**Формула бампера** (`tof_array.cpp`, `virtual_drone.py:_compute_bumper`):

```
для каждого луча i ∈ {FRONT, REAR, LEFT, RIGHT}:
    если d_i = NONE или d_i ≥ d0 = 450 мм:  коррекция = 0
    d = max(d_i, d_min = 30 мм)
    mag = min( k · (1/d − 1/d0), MAX_DEG = 15° ),  k = 3375 град·мм
    FRONT  → pitch += +mag   (нос вверх / назад)
    REAR   → pitch += −mag
    LEFT   → roll  += +mag   (крен вправо)
    RIGHT  → roll  += −mag
если любой d_i < 150 мм → emergency = true
если d_down < 100 мм → floor_guard = true (throttle ≥ 450)
```

Характерные точки кривой при `k = 3375`, `d0 = 450`:

| `d`, мм | `mag`, ° | Режим |
|---:|---:|---|
| 450 | 0.0 | порог, коррекция не начинается |
| 400 | 1.1 | мягкое уклонение в коридоре |
| 300 | 5.0 | заметное отталкивание |
| 250 | 7.5 | активное уклонение |
| 150 | 15.0 | насыщение `MAX_DEG` |
| < 150 | 15.0 + `emergency` | аварийная ситуация |
| < 100 (down) | — | `floor_guard` |

**Методика подбора `k`:**

- Стартуйте с `k = 3375` (соответствует текущей прошивке). Уменьшение `k` → более поздняя и мягкая коррекция (выше риск касания), увеличение → более «жёсткая» реакция (раскачка, перерегулирование).
- Насыщение наступает при `d_sat = 1 / (MAX_DEG/k + 1/d0)`. При `k=3375` это `150 мм`; если хотите начинать сильнее реагировать раньше, поднимите `MAX_DEG` до 18–20° или `k` до 4000–4500, но контролируйте перерегулирование.
- Пропорциональный член без D-демпфирования может давать колебания крена в узком коридоре: смотрите `roll_deg` в CSV, амплитуда должна затухать, а не нарастать.

**Команда и оценка:** запустите `labyrinth_1`, 1–3 дрона, лог в CSV; анализируйте `wall_touches` и `speed_mps`:

```bash
python sim_runner.py --drones 3 --maze labyrinth_1 --headless --duration 90 \
    --csv-log bumper.csv
python - <<'PY'
import csv, collections
rows = collections.defaultdict(list)
for r in csv.DictReader(open("bumper.csv")):
    if r["state"] in ("SERVER_GUIDED", "AUTONOMOUS"):
        rows[r["drone_id"]].append(r)
for did, rs in rows.items():
    touches = max(int(x["wall_touches"]) for x in rs)
    speeds = [float(x["speed_mps"]) for x in rs]
    print(f"d{did}: touches={touches}, avg_speed={sum(speeds)/len(speeds):.2f} m/s, "
          f"max_speed={max(speeds):.2f} m/s")
PY
```

**Критерии приёмки (ориентиры):**

| Метрика | Цель | Комментарий |
|---|---|---|
| Касания стен | ≤ 1–2 на 100 м пути | `wall_touches` не накапливается лавинообразно |
| Скорость в коридоре | 0.4–0.8 м/с | стабильная, без резких пиков |
| Скорость в повороте | ≤ 0.35 м/с | `NAV_TURN_RATE_DPS = 60 °/с`, доворот `75°` |
| Колебания крена | затухающие, `|roll| < 12–15°` | без нарастающей раскачки |
| Реакция на фронт < 450 мм | поворот/замедление до касания | красные лучи в GUI подтверждают порог |

Поворотная логика `autonomous_nav`: при `front < NAV_FRONT_TURN_MM (450 мм)` выбирается сторона с большим свободным пространством (`left ≥ right` → влево), доворот `75°` при `60 °/с`, таймаут `1400 мс`; при `front < 700 мм` скорость снижается линейно. Для разворота в тупике — `180°` с таймаутом `3200 мс`.

### 3.2 Сценарий 2 — Blackout Test (обрыв связи с сервером, клавиша `B`)

**Что проверяем:** бесшовный уход в `SWARM_STATE_AUTONOMOUS_SWARM`, эшелонирование по высоте, взаимное уклонение по ESP-NOW RSSI и ретрансляцию из тупиков.

**Механика blackout в симуляторе:**

- Клавиша **B** включает `bridge.blackhole_control = True`: сервер продолжает слать `ControlPacket`, но роутер их дропает (`control_blackholed++`); борта перестают получать команды.
- Через `SERVER_LOSS_AUTONOMY_MS = 200 мс` после последнего `ControlPacket` каждый борт в `ARMED` переходит в `AUTONOMOUS_SWARM`: включаются бортовой HSV-детектор (если ещё есть цель) и `AutonomousNav`, камера переходит на QVGA/15 FPS/quality 12.
- ESP-NOW при этом **продолжает работать** (это отдельный радиоканал). Маяки идут на 15 Гц; миссии/цель — 5 Гц; relay — 5 Гц.
- **Failsafe 2 с**: `FULL_LOSS_EMERGENCY_MS = 2000 мс` срабатывает только если **и сервер, и ESP-NOW** потеряны одновременно, и **только при `--strict-failsafe`** (в обычном режиме при потере только сервера борт остаётся автономным). Это соответствует реальной прошивке: потеря сервера → автономия, полная потеря связи → `EMERGENCY_LAND`.

**Эшелонирование по высоте:**

```
altitude_layer_mm = 350 + (drone_id % 3) * 150
→ drone 0/3/… : 350 мм
→ drone 1/4/… : 500 мм
→ drone 2/5/… : 650 мм
```

Управление высотой в автономии: `throttle = clamp(500 + 0.5·(target_mm − down_mm), 280, 820)`, сглаживание первого порядка `α = clamp(dt·5, 0, 1)` (`NAV_ALT_KP = 0.5`, `NAV_HOVER_THROTTLE = 500`).

**Взаимное уклонение по виртуальному ESP-NOW:**

- Соседи считаются «близкими», если `|Δz| ≤ 0.45 м` и горизонтальная дистанция `dist_h ≤ 1.0 м`; сила `strength = 1 − dist_h`.
- Суммируются проекции на оси корпуса: `f_comp` (вперёд/назад), `r_comp` (вправо).
- Команды: `Δroll = clamp(r_comp·18, −12, 12)°`, `Δpitch = clamp(−f_comp·18, −12, 12)°`; в rate-режиме умножаются на 8 (0.1°/с единицы).

**Ретрансляция (SwarmRelayPacket):**

- `SwarmRadio` строит граф достижимости по `_link_ok` (порог `range_m = 8.0 м`, RSSI > −92 дБм, модель `RSSI = −42 − 10·n·log10(d)`, `n = 2.2`, шум σ=1.5 дБм).
- BFS с `TTL = SWARM_RELAY_DEFAULT_TTL = 16`; выбирается наиболее далёкий достижимый шлюз; пакет `pack_relay(kind, origin, msg_id, payload, relay_id=gateway, ttl=max_ttl−hops, hops)`. Телеметрия/статус камеры уходят в 5601 как relay; в консоли видно `relay orig/fwd/max_hops`.
- Сценарий «тупик»: поместите дрон за пределы прямого радиуса, но с цепочкой соседей (например, `--espnow-range 4.0`, 3–5 дронов в лабиринте) — трафик должен доходить до 16 хопов (проверяется `tests/sim/test_relay_hops.py`).

**Процедура теста:**

```bash
# Запуск с логом; при желании включить строгий failsafe
python sim_runner.py --drones 5 --maze labyrinth_2 --espnow-range 5.0 \
    --csv-log blackout.csv
```

1. В HUD нажать `A` (arm) и дождаться полёта.
2. Нажать **B** (в консоли: `[KEY B] Server ControlPacket link: LOST`).
3. Наблюдать: все борта через ~0.2 с в состоянии `AUTONOMOUS`, `camera QVGA`, высоты 350/500/650 мм, красные/зелёные лучи бампера активны.
4. Перевести цель клавишей **T**, убедиться, что найденная одним бортом цель распространяется по ESP-NOW (`SwarmMissionPacket`) и соседи корректируют курс к `shared_target`.
5. Для проверки полного failsafe: остановить/заглушить сервер (или поднять симулятор с `--strict-failsafe` и отключить ESP-NOW, выставив `--espnow-range 0.1`), через 2 с борта должны перейти в `EMERGENCY_LAND` и по посадке — в `FS_DISARM`.

**Критерии приёмки:**

| Проверка | Ожидание |
|---|---|
| Переход в автономию | ≤ 0.3 с после blackout у всех бортов |
| Высотные эшелоны | стабильные 350 / 500 / 650 мм ± 40 мм |
| Взаимное уклонение | нет схождений/касаний между бортами в коридоре |
| Ретрансляция | `relay_max_hops ≥ 2` при разнесённых бортах, потери не растут лавинообразно |
| Строгий failsafe | `EMERGENCY_LAND` ровно через 2 с полной потери, посадка и `FS_DISARM` |
| Возврат управления | после снятия `B` и повторного arm — борт возвращается в `SERVER_GUIDED` |

### 3.2.1 Сценарий 2.1 — Подавление радиодиапазона и ИК-резерв (клавиша `J` / `--rf-jam-at`)

**Что проверяем:** при подавлении 2.4 ГГц (ESP-NOW) борта автоматически включают ИК-приёмопередатчики и продолжают координацию роя (маяки, взаимное уклонение, обмен целью) по резервному каналу.

**Механика в симуляторе:**

- Подавление включается клавишей **J** или аргументами `--rf-jam-at S --rf-jam-duration S`; `SwarmRadio.rf_jammed()` дропает все ESP-NOW линки, включая relay.
- Каждый борт следит за временем последнего валидного RF-кадра. Через `SWARM_RF_SUPPRESS_TIMEOUT_MS = 1200 мс` тишины он поднимает `ir_active`: маяки идут через `SwarmIrFrame` (тип `BEACON`/`MISSION`) с флагами `BEACON_FLAG_IR_LINK` / `MISSION_FLAG_IR_LINK` на 350/700 мс, дальность `--ir-range` (5 м), ИК не подвержен радиопомехам.
- Принятый по ИК маяк немедленно активирует ИК у соседей; данные попадают в ту же таблицу соседей и `shared_target`, поэтому уклонение/эшелонирование работают. `note_swarm_rx` обновляется и по ИК, поэтому строгий failsafe не срабатывает, пока ИК-связь есть.
- После снятия подавления ESP-NOW восстанавливается, и через `SWARM_RF_RESTORE_TIMEOUT_MS = 1500 мс` ИК-передатчики выключаются.

**Процедура теста:**

```bash
python sim_runner.py --drones 3 --maze labyrinth_1 --standalone \
    --rf-jam-at 5 --rf-jam-duration 15 --ir-range 6
# или вручную: запустить и нажать J
```

1. Дождаться обмена по ESP-NOW (`espnow tx/rx > 0`, `IR active=0`).
2. Включить подавление (`J` или `--rf-jam-at`): в консоли `[RF-JAM]`, затем через ~1.2 с `IR active=3`, растут `tx_b/rx_b`, в CSV `ir_fallback=1`.
3. Убедиться, что соседи продолжают уклоняться, а найденная бортом цель доходит до остальных (растут `shared_target_updates`, `rx_ir_missions`).
4. Снять подавление: через ~1.5 с `IR active=0`, `ir_deactivations` растёт, снова идут RF-маяки.

**Критерии приёмки:**

| Проверка | Ожидание |
|---|---|
| Включение ИК | все борта в радиусе ИК переходят на резерв через ~1.2 с после подавления |
| Координация по ИК | `rx_ir_beacons > 0`, `rx_ir_missions > 0`, `shared_target_updates` растёт |
| Флаги | в ИК-кадрах `BEACON_FLAG_IR_LINK` / `MISSION_FLAG_IR_LINK`, в CSV `ir_fallback=1` |
| Возврат | после снятия помех ИК гаснет через ~1.5 с, RF-обмен восстанавливается |

### 3.3 Сценарий 3 — Многобортовой поиск и распределение секторов

**Что проверяем:** эффективность роя при поиске цели, качество движения и удержания цели в центре кадра.

**Метрики (источник — CSV + консоль):**

| Метрика | Как считается | Целевой ориентир |
|---|---|---|
| Время обнаружения цели (борт) | `target_onboard_s` — первый кадр, где `det_found=1` | ≤ 25–40 с на `labyrinth_1` (3 борта) |
| Время обнаружения цели (сервер) | `target_server_s` — момент, когда сервер включил tracking (28 FPS) | ≤ 15–25 с, не хуже onboard + задержка канала |
| Касания стен на 100 м | `100 · Δwall_touches / Σ_step_dist` по траектории `(x,y,z)` | ≤ 2–3 на 100 м/борт |
| Стабильность удержания в центре | доля времени с `|err_x| < 0.2` и `|err_y| < 0.25` после захвата | ≥ 80 % в активном трекинге |
| Покрытие/распределение | число уникальных ячеек/секторов, посещённых разными бортами | без «толпы» в одном коридоре |
| Скорость прохождения | средняя/медианная `speed_mps` | 0.4–0.8 м/с |

> **Примечание:** `err_x/err_y` в CSV не пишутся — для расчёта стабильности центра добавьте их в CSV-строку (в `sim_runner.py`, блок записи `csv_writer.writerow`) или логируйте `d.detection.err_x/err_y` отдельным скриптом. Для чистоты эксперимента фиксируйте `--maze-seed`.

**Расчёт касаний на 100 м по CSV:**

```bash
python - <<'PY'
import csv, math, collections
rows = collections.defaultdict(list)
for r in csv.DictReader(open("search.csv")):
    rows[r["drone_id"]].append(r)
for did, rs in rows.items():
    dist = 0.0
    for a, b in zip(rs, rs[1:]):
        dx = float(b["x"]) - float(a["x"])
        dy = float(b["y"]) - float(a["y"])
        dz = float(b["z"]) - float(a["z"])
        dist += math.sqrt(dx*dx + dy*dy + dz*dz)
    touches = max(int(x["wall_touches"]) for x in rs)
    per100 = 100.0 * touches / dist if dist > 1e-6 else 0.0
    print(f"d{did}: path={dist:.1f} m, touches={touches}, touches/100m={per100:.2f}")
PY
```

**Процедура распределённого поиска:**

- 3–5 бортов в `labyrinth_1`/`labyrinth_2`; `--standalone` (без сервера) для проверки чистой бортовой автономии или с сервером для проверки `active_tracker_id` (сервер назначает трекером борт с лучшей уверенностью; остальные остаются на эшелонах и поиске).
- При блэкауте борта обмениваются направлением на цель (`SwarmMissionPacket.target_rel_cm` → мировая точка `_shared_targets`); при виде цели соседом остальные подтягиваются к её координатам. Проверяйте по `relay`/`shared_target_updates`.
- **Общая модель видения (shared vision):** контакт в `SwarmMind` обнаруживается только внутри переднего конуса камеры (`camera_half_fov_deg = 33°`) и при свободной линии видимости (в симуляции — raycast, в unit-тестах — сеточный LOS по `open_east/open_north`). Показатели в сводке `SWARM-MIND`: `seen=` (контакты, видимые кем-либо сейчас) и `vis_cells=` (покрытые клетки общей карты обзора); контакт за спиной одного борта должен появляться с `witnesses` соседа, а за стеной — отсутствовать.
- Для ускорения покрытия используйте `testing_arena` (5×5) как быстрый smoke-тест, `labyrinth_2` — как полноценный стресс.
- **Карта местности (отдельная опциональная подготовка):** `--map-setup` запускает разовый облёт без противников (`--map-timeout`, `--map-coverage`), сохраняет карту и секторы в `--map-file` (по умолчанию `sim/models/maps/<maze>_<seed>.json`) и завершает прогон. В обычных вылетах сохранённая карта подхватывается автоматически (`premap=1` в сводке; отключается `--no-map`), а `SwarmMind.update()` не содержит фазы MAPPING — реакция начинается сразу. В сводке режима подготовки видно `phase=MAP map=NN%`.
- **Противники на HUD-карте (SITL):** при запуске с манекенами (`--training`/`--assault`) симулятор 5 раз/с шлёт серверу пакет `SWARM_MAGIC_SIM_OPPONENTS` с координатами противников относительно центра старта; сервер хранит их с TTL 1.5 с и рисует на панели `SWARM MAP` треугольниками `E<id>` (красный — угроза, жёлтый — сдался, серый — без оружия). Фид только для симулятора, на реальном железе не используется.
- **Потеря борта и recon:** при исчезновении борта из обмена дольше `drone_timeout_s` (1 с) свободный борт получает режим `RECON`; в сводке растут `lost=`/`recon=`, `--recon-timeout` ограничивает длительность задачи. Проверяйте также сценарий с одним бортом, выключенным/выведенным из строя (см. `ReconTests`).
- **Attack-first DRT (`resilient_tasking.py`):** у каждого борта есть `MissionLease` (монотонный `epoch`, сектор/резервный сектор, высотный слой, TTL); более старые lease игнорируются. Уровни деградации `D0..D4` вычисляются с гистерезисом: `D0` — сервер+рой+сенсоры, `D1` — потерян сервер/канал, `D2` — нет ни сервера, ни связи роя, `D3` — низкая батарея/потери/отказ сенсоров, `D4` — борт физически не может лететь (безопасная посадка). Политика низкого заряда задаётся в `MissionLease.battery_policy`/`SwarmConfig.battery_policy`: по умолчанию `RETURN_TO_CHARGE` (возврат к точке старта/зарядной площадке, режимы `RTB`/`CHARGE`), оператор может выбрать `LAST_PASS` — тогда атака/сектор продолжаются. В сводке `SWARM-MIND` добавлены `deg=` (уровень по каждому борту) и `fsm[exec/eng/search/evade/land]`. FSM: `EXECUTE_TASK → ENGAGE → SEARCH_LOST_TARGET` (поиск last-known точки `search_timeout_s`), `EVADE` как временный оверлей при обстреле. При РЭБ `SwarmRadio.resilient_link_ok` пропускает сообщения роя через ИК-LOS; сектор потерянного борта по кольцу забирает следующий живой (`sector_takeover`), что проверяется в `tests/sim/test_resilient_tasking.py`.

Юнит-тесты (из корня репозитория): `python3 -m unittest discover -s tests -p 'test_*.py'` (симуляция: `tests/sim`, сервер: `tests/server`).

---

### 3.4 Новые сценарии обучения (магнитный детектор, ПВО, уклонение, гонки, погода)

В непрерывный цикл `train_all_cycle.py` добавлены сценарии (индексы первых 7
сохранены для совместимости с чекпоинтами):

7. `pvo` — **ПВО как функция роя «камикадзе»**: это не отдельный вид дронов,
   а режим тех же стандартных `VirtualDrone`; координатор `SwarmMind.update_pvo`
   назначает цели и BFS-маршруты, рой (4 дрона) взлетает из стартовой комнаты
   и таранит вражеских атакующих дронов (контактный взрыватель, без
   пушки/ракет). Израсходованный дрон перезапускается из своего слота через
   `respawn_s`; CEM настраивает 8 параметров роевого ПВО;
8. `solo_pvo_onboard` — **один наш дрон против оптоволоконных и дронов
   ближнего действия** (роль ПВО — **только таран**, без пирозаряда и шокера;
   поражение при физическом контакте ≤0.48 м): BFS-перехват в блокирующей
   клетке на финальном подлёте к активу, атакующие выходят последовательно,
   чтобы одиночный перехватчик успевал на каждый рубеж; автономно: бортовая
   система чувств (магнитно-индуктивный детектор `firmware/onboard`,
   FPV-зрение, акустика) обнаруживает и сопровождает цель;
9. `solo_pvo_perimeter` — то же совместно с системой **«Периметр»**: 6
   стационарных 24-битных постов (`firmware/perimeter`), ассоциация по частоте,
   локализация по отношениям амплитуд (инвариантна к неизвестному магнитному
   моменту), трилатерация, alpha-beta фильтр с компенсацией задержки
   спектрального тракта; фиксы передаются на борт;
10. `mag_detector` — CEM-обучение пороговых параметров детекторов
    (`threshold_db`, `alert_min_conf`) onboard и perimeter на детальных
    синтетических пролётах с RPM-маскированием собственных моторов, шумовыми
    участками (ложные тревоги) и оценкой ошибки локализации; результат
    сохраняется в `sim/models/mag_tuned.json` и используется сценариями;
11. `evade_drone` — контратака против атакующих дронов (оптоволоконный/ближний)
    по **слиянию всех органов чувств**: магнитный резонансный след, визуальное
    наблюдение, акустический след; обучаемая evasion-политика (4×15) учится
    сближаться, уклоняться высшим пилотажем и таранить атакующего (награда за
    таран, штраф за промахи и простой);
12. `evade_melee` — контратака против атак **палками, дубинами, трубами,
    камнями, кирпичами, кулаками и ногами**: замах/удар/бросок, баллистика
    камней с ветром, зоны поражения по дальности/высоте/сектору; обнаружение
    зрением и акустикой (замах слышен до удара), уклонение от удара и таран
    атакующего (он отшатывается и отбрасывается);
13. `race_maze` — скоростное прохождение лабиринта одной спортивной рамой:
    BFS-трасса ворот, **переменная масса 420–700 г** (фиксированная тяга
    моторов, автомат компенсации веса), racing-политика 3×12 с признаком массы,
    штрафы за касания/падения, бонус за ворота/круги/скорость; на уличных
    локациях включается погода (ветер, порывы, дождь).

Подробная симуляция детектора (`sim/mag_detector.py`) повторяет прошивки
`onboard`/`perimeter`/`mag` один-в-один: БПФ, окна Blackman-Harris, маскирование
гармоник собственных моторов по `TelemetryRpmPacket`, слепое отбеливание,
медианный CFAR, интерполяция пика, трекер подтверждения/сброса, флаги
`ALERT/TARGET_LOCK/HARMONIC/SATURATED/RPM_CANCELLED`. Сигнальная модель
учитывает гармоники чужих моторов, спад 1/r^falloff, шум, насыщение АЦП и
экранирование. Тесты `tests/test_mag_detector.py` сверяют Python-реализацию с
собранными C++ DSP/трекером всех трёх прошивок.

Уклонение использует `sim/threat_senses.py`: визуальный сенсор (FOV, LOS,
погода), акустический (тон моторов, замах, свист камня; затухание стенами,
маскировка дождём/ветром), магнитный (точный DSP onboard + оценка дальности по
амплитуде и пеленга с точностью, растущей с confidence) и слияние треков с
источниками. Политика контратаки `sim/evasion_policy.py` (4×15 → v_fwd, v_right,
v_up, yaw) обучается CEM в обоих сценариях; награда даётся за сближение и
таран атакующего, а не за бегство; trust-region не даёт весам насытиться в
bang-bang контроллер.

**Контратака под огнём (Fight, not flight).** Если по рою открыт огонь
(очередь по борту, попадание или пролёт пули ближе 1.6 м), обстреливаемые
борта резко уходят ниже линии огня на обратной тяге (100% при запасе высоты,
60% у пола) с расчётом тормозной дистанции по нижнему ToF и без касания пола.
Затем рой делится по ролям: `ram`+`pyro` — низкая группа (стелются у пола,
выныривают и таранят/бросают пирозаряд), `shock`/`scout` и остальные `pyro` —
верхняя (взмывают к потолку, переворачиваются «пузом кверху», обратной тягой
держат зазор 25 см от потолка по перевёрнутому ToF, проходят по потолку с
фигурами высшего пилотажа и спускаются с тыла стрелка, замыкая окружение).
Цель всех групп — стрелок; в `outdoor`/низких потолках верхняя группа идёт
аэробатическим обходом сверху без переворота. Alert и координаты стрелка
передаются через `SwarmMind`/ESP-NOW и в dead-hand.

**Противник: бегство и гибель.** Человек после **4–5 попаданий дронов**
ломается и бежит (`[ROUT]`, `fleeing`, перестаёт быть угрозой и уходит к
самому дальнему выходу); робопёс без морали уничтожается после **9–10
попаданий** (`[KILL]`, `dead`). Пороги назначаются каждому противнику
случайно в этих диапазонах (колонки `enemies_dead/enemies_fled`).

**Обучение до победы.** Эпизод считается победой (`victory=1`), когда все
атакующие нейтрализованы (убиты/бегут/сдались) и хотя бы один дрон роя
жив; для `pvo` — 0 попаданий по активу и перехвачена волна; для `solo_pvo` —
0 прорывов и есть перехват. Флаг `--stop-on-victory`
останавливает цикл, когда все выбранные боевые/ПВО сценарии записали победу;
`--scenarios` ограничивает набор сценариев. Видео можно писать с нескольких
ракурсов: `--views top,iso,side,reverse` (базовый `top` сохраняет прежние
имена файлов, дополнительные — `...__<view>.mp4`).

Погода (`sim/weather.py`) детерминирована по seed и локации: помещения всегда
`calm`, улица/парковка — `clear/breeze/strong_wind/gusty/rain/storm`. Ветер
меняет относительную скорость в аэродинамике, создаёт порывистый момент,
дождь/ветер увеличивают шум ToF и снижают дальность зрения/акустики; дождь
слегка снижает тягу. Погода применяется и к существующим уличным сценариям
цикла, метрика пишется в колонку `weather`.

### 3.4.1 Боевая реалистичность: физические столкновения, роли, потери и матка

- **Физическое столкновение с человеком.** Таран (`ram`) и подрыв (`pyro`) больше
  не «стирают» манекен и не телепортируют его: дрон отскакивает и на 0.35 с
  переходит в восстановление, человек получает импульс отталкивания по вектору
  удара, отшатывается (скорость до 3.2 м/с, торможение 2.2 м/с²), остаётся
  живой угрозой и после восстановления продолжает идти к цели. Счётчик
  `staggered`/`intercepted` считает отшатывания, а не уничтожения.
- **Все типы дронов и увеличенные локации.** Цикл обучает смешанный рой из
  **4 БПЛА, изначально без нагрузки**: все стартуют как чистые тараны
  (`assign_unloaded_swarm`).  На базе (зелёная площадка у ядра/старта)
  лежит фиксированный запас на матч: **1 коилган (3 выстрела)**,
  **3 пиротехники** и **1 тазер на 15 ударов током**.  Дрон подлетает,
  садится на базу и берёт следующий предмет; `assign_mixed_roles` остаётся
  для ручных переопределений ролей.
  `shock`/тазер дистанционно оглушает цель на 1.7 с (кулдаун 1.5 с, радиус
  3.5 м, **15 зарядов на матч**, каждый удар считается за 3 попадания),
  `scout` держит дистанцию и не таранит, `pyro` несёт заряд (3 пиротехники
  на матч, взрыв считается за 3 попадания каждому в радиусе), **`emag` /
  коилган** — **3 выстрела** (каждый выстрел — 5 попаданий, дистанция до
  14 м, дистанция ~4.2 м), после чего дрон либо идёт на **таран-камикадзе**
  (цель ближе 2 м или запас пуст), либо возвращается на базу за следующей
  нагрузкой. Все локации цикла
  увеличены (`scale` 1.5–1.6, `underground_parking` 1.1 поверх 200×200 м),
  масштаб прокидывается в `MazeBuilder.build(..., scale=...)` для всех
  сценариев (включая гонки, уклонение и ПВО).
- **Контратака, а не ожидание.** Защитники используют прямые маршруты
  перехвата без «зачистки комнат» (`fast_intercept_waypoints`, 1.8 м/с,
  перепланирование 0.2 с, буст тангажа/крена/рыскания) и распределение целей
  с учётом роли; `scout` предпочитает внешние угрозы, штурмовые роли — самых
  опасных/близких к матке.
- **Матка не уничтожает противника.** Если атакующий дошёл до синей метки
  матки, он уничтожает её (метка заменяется обломками и очагом пожара,
  `breaches += 1`), сам остаётся жив и отходит к выходу, а весь рой
  автоматически переходит в автономный dead-hand режим (`SwarmMind`,
  `mothership_online=False`, `force_dead_hand`).
- **Реалистичный спецназ.** Стрелки ведут 4-раундные очереди с задержкой
  реакции 0.65 с и дисперсией 0.24 м; попадание (0.17 м) снимает 25 HP из 100,
  четыре попадания сбивают дрон (`shot_down`, `drone_losses`). Бойцы
  перемещаются перебежками/укрытиями, применяют светошумовые (2.8 с слепоты) и
  дымовые шашки (6 с), при этом оптика отключается (`optics_available=False`,
  FPV белый/шумный), а борт автоматически переходит на ToF/IMU и локальную
  навигацию (`backup_sensors_active`, `sensor_failures`,
  `sensors_ok["optical"]=False`). В историю цикла добавлены колонки
  `drone_losses`, `flashbangs`, `smokes`, `staggered`, `shock_zaps`.

- **Робособаки с автоматом на спине.** В `TrainingScenario` добавлены
  четвероногие боевые роботы (`robot_dogs`): они не сдаются, вооружены
  автоматической винтовкой на спине (очереди 6 выстрелов, кулдаут 1.1 с,
  20 урона), быстрее людей на 25 %, могут двигаться во время стрельбы, тяжелее
  человека (таран отталкивает лишь на ~55 %), электрошок их оглушает, вспышка
  ослепляет оптический прицел, пиротехнический заряд временно выводит из строя.
  Робособаки есть на всех локациях цикла (`robot_dogs` 1–3) и в отдельном
  сценарии `dog_assault` (3 человека + 4 робособаки).
- **Слух противника.** Люди слышат шум моторов дронов на 14 м, робособаки — на
  17 м, с учётом громкости (`motors_actual`) и ослаблением ×0.45 через стены.
  Услышав дрон, противник бросает маршрут/патруль и идёт на звук (перепланируя
  путь каждые 0.55 с, удержание цели 1.4 с), затем возвращается к задаче.
  Тихие и сбитые дроны не слышны; в статусе `heard=` / `investigating=`.
- **Видео всех типов тренировок.** `tools/record_all_training_videos.py`
  записывает видео 1600×900@20 fps на каждую пару «сценарий × локация».
  Боевые сценарии и ПВО пишутся **до победы или поражения** (без добивки до
  фиксированной длины; предохранитель `--max-duration`, по умолчанию 120 с),
  остальные — `--duration` (по умолчанию 30 с). Камера следует за центром
  роя/действия, поддерживает `--zoom` (по умолчанию 0.78: обзор ~90 % сцены; больше — шире) и
  ракурсы `top/iso/side/reverse`, маркеры компактные; обученные политики
  берутся из `sim/models/cycle/policy_<scenario>.npz`.
  `tools/record_all_after_cycle.sh` ждёт завершения цикла и запускает запись.

- **Физическая светошумовая граната и контрмеры.** Светошумовая граната
  теперь реальный метаемый снаряд: вылетает из руки противника, летит
  баллистически под гравитацией, отскакивает и взрывается через 1.05 с (или
  при контакте с дроном). Взрыв даёт яркую вспышку и ударную волну в радиусе
  4.2 м, которая физически отбрасывает коптер (`VirtualDrone.apply_blast`:
  прибавка скорости до ~3 м/с, вращение, короткий перерыв управления, урон
  вблизи). У дрона есть автоматическая **контрмера против ослепления**
  (кулдаун 7 с, сокращает время слепоты на 55 %, `flash_countermeasures`), а
  при выключенной оптике он **не останавливает контратаку**: работает
  электромагнитное зондирование (`SwarmMind._em_detect` — сигнатуры
  робособак/металлического оружия, делится по радиосети) и роевое
  целеуказание по общим контактам. То же реализовано в прошивках:
  `firmware/cam` детектирует пересвет (`frameIsFlashBlinded`), блокирует
  экспозицию/усиление (`setAntiFlash`), шлёт `CTRL_FLAG_OPTICAL_BLIND`;
  `firmware/fc` при слепоте продолжает атаку по общему роевому/радарному
  таргету или по электромагнитному пеленгу (`[FC] optical blind ->
  continue counterattack with EM bearing + swarm relay`).

## 4. Регламент переноса параметров из симуляции на реальное железо (Sim-to-Real Transfer)

### 4.1 Таблица соответствия параметров

| Параметр / логика | Где в коде | Переносится 1-в-1? | Обязательная стендовая донастройка | Обоснование / риск |
|---|---|---|---|---|
| 5× ToF: пороги бампера `d0=450`, `d_min=30`, `MAX_DEG=15`, `k=3375`, `emergency=150`, `floor_guard=100` | `tof_array.h`, `virtual_drone.py` | **Да** (пороги и формула) | Проверить реальный шум/задержку VL53L1X, при необходимости подобрать `k` и `MAX_DEG` на раме | Геометрия и шум близки; возможны выбросы на тёмных/блестящих поверхностях |
| `TOF_TIMING_BUDGET_MS=20`, `TOF_MAX_AGE_MS=100`, `TOF_POLL_PERIOD_MS=10`, Short Distance до 1.3 м | `tof_array.h`, `virtual_drone.py` (`TOF_MAX_RANGE_M=1.3`) | **Да** | Проверить I2C-конфликты и `dataReady()` на реальной шине | Симулятор выдаёт отсчёты мгновенно; дальность согласована с `VL53L1X::Short` |
| HSV-диапазоны (`h_min..v_max`), `min_area`, `max_area`, `min_confidence`, `target_width_mm` | `config.py` → `MissionTargetPacket` → `edge_cv.cpp` | **Да (стартовые значения)** | Перекалибровать под реальное освещение, объектив OV2640 и JPEG-артефакты | В симуляторе рендер идеализированный, на ESP32 — Bayer/JPEG/шумы и автоэкспозиция |
| Логика `autonomous_nav` (состояния FORWARD/TURN, `NAV_FRONT_SLOW_MM=700`, `FRONT_TURN=450`, `TURN_ANGLE=75°`, `TURN_RATE=60°/с`, таймаут 1400 мс) | `autonomous_nav.h/.cpp`, `virtual_drone.py` | **Да** (алгоритм и пороги) | Проверить на реальных оборотах/инерции; при необходимости изменить скорость доворота и таймауты | Логика отвязана от физики, но реальная инерция и задержка управления меняют «перелёт» угла |
| Обученная CEM-политика `3×10` (веса из `train_all_cycle.py`) в `AUTONOMOUS_SWARM` | `trained_policy_data.h/.cpp`, `policy_runtime.py`, `export_to_firmware.py`, `pid_mixer.cpp` | **Да** (веса, нормализация, знак тангажа — 1-в-1, проверяется `--verify` и `tests/test_firmware_model_parity.py`) | Стендовая обкатка на привязи; скорость на борту пока не оценивается (нули); цель подаётся из shared vision/радара | См. §4.5: политика обучена на синтетической динамике; нужны оценка скорости и дообучение после калибровки |
| Тайминги Failsafe: `SERVER_LOSS_AUTONOMY_MS=200`, `FULL_LOSS_EMERGENCY_MS=2000`, `ARM_PACKETS_REQUIRED=10` | `firmware/fc/main.cpp`, `virtual_drone.py` | **Да** | Проверить реальную задержку Wi-Fi/ESP-NOW и потерю пакетов; при необходимости увеличить окна | В симуляторе сеть идеальна; в реальности возможны всплески потерь |
| Altitude layers `350 + (id%3)*150`, `NAV_ALT_KP=0.5`, `NAV_HOVER_THROTTLE=500`, `NAV_THROTTLE_MIN/MAX=280/820` | `autonomous_nav.h`, `swarm_coordinator.py` | **Частично** | **Hover throttle и пределы тяги — стендовая настройка**; `KP/PID` — по логам реального висения | Реальная тяга, масса и просадка 4S меняют «500 = висение» |
| Каскадные PID углов/скоростей: `angle 6.0`, `rate roll/pitch 1.4/0.04/0.006`, `yaw 2.0/0.05/0` | `pid_mixer.cpp` | **Нет (только как старт)** | **Обязательно** перетюнить на реальных моторах/раме с MPU-6050: вибрации, задержка IMU, Looptime | Вибрации и шум гироскопа увеличивают D-составляющую и могут вызвать автоколебания; в симуляторе IMU идеален |
| Внешние PID сервера: `outer_roll/pitch_kp=22`, `outer_yaw_kp=140/kd=15`, `inner 4.0/0.15` | `config.py`, `swarm_coordinator.py` | **Частично** | Проверить на реальной задержке видео и динамике; при задержке >100 мс снижать kp | Петля «камера→UDP→сервер→UDP→FC» на железе имеет задержку |
| Политика камеры: search 7 FPS/q18/VGA, track 28 FPS/q12/VGA, autonomous 15 FPS/q12/QVGA | `config.py`, `cam_config.h`, `virtual_drone.py` | **Нет (значения — старт)** | **Обязательно** проверить реальную задержку JPEG-энкодера и пропускную способность Wi-Fi; подобрать FPS/quality | На ESP32-CAM кодирование JPEG и Wi-Fi TX занимают десятки мс; VGA@28 FPS может быть недостижим |
| Модель батареи: 2S-диапазон (8400/6000 мВ) | `virtual_drone.py` | **Нет** | **Исправить на 4S:** full 16.8 В, warning 14.0 В, critical **13.2 В**; откалибровать делитель `10к/1.8к` и ADC | В симуляторе 2S; реальный борт 4S (см. HARDWARE_AND_SCHEMATICS.md) |
| Масса/инерция/сопротивление: 420 г, `diag(0.0018,0.0018,0.0032)`, `drag_quad=0.06`, `restitution=0.45` | `virtual_drone.py` | **Нет (оценка)** | Взвесить реальный борт, проверить ЦТ, упругость TPU-дактов и реальные воздушные свойства | Реальная рама/аккумулятор/провода меняют массу и инерцию |
| Тяга/моторы: `T = mg · motor/2000`, `τ=0.05 с` | `virtual_drone.py` | **Нет** | Снять тягу на стенде (thrust stand), задать кривую тяги и инерцию винтов, проверить DShot/PWM | Реальные моторы имеют нелинейную кривую тяги и задержку ESC |
| ESP-NOW: `range=8 м`, `n=2.2`, порог −92 дБм, 15 Гц beacon, 5 Гц mission/relay, TTL 2 | `swarm_radio.py`, `protocol.h` | **Частично** | Замерить реальный RSSI в помещении, подобрать TTL/периоды/порог | Стены, люди и антенны меняют затухание; симулятор использует log-distance модель |
| CRC16-CCITT, структуры пакетов, magic, порты 5600/5601/5602 | `shared/protocol.py/.h` | **Да, байт-в-байт** | Ничего | Это единый контракт, проверяется идентичностью struct |
| Команды/флаги состояний FSM, `CTRL_FLAG_*`, `SWARM_STATE_*`, роли | `protocol.py/.h`, `firmware/fc/main.cpp` | **Да** | — | Логика уже общая |
| `CAMERA_TILT_DEG=15°`, `VFOV=52°`, фокус 250/500 px | `virtual_drone.py`, `edge_cv.cpp` | **Нет (геометрия)** | Замерить фактический наклон кронштейна и FOV объектива OV2640; пересчитать фокус | Иное поле зрения меняет `dist_mm` и `err_x/err_y` |

### 4.2 Порядок донастройки на стенде

1. **Электрика и логика без винтов («холодный» тест).**
   - Проверить питание 4S → BEC 5 В → LDO 3.3 В, токи, TVS, полярность.
   - Пустить `pio run -e ... --target upload` для `firmware/fc` и `firmware/cam`; проверить `Serial` логи: I2C-скан (MPU-6050 `0x68`, VL53L1X `0x30–0x34` после XSHUT-инициализации), `edge_cv.begin()`, Wi-Fi/UDP-регистрацию на сервере.
   - Убедиться, что `server` видит борт в HUD, телеметрия 50 Гц, `CamStatus` 1 Гц.
2. **MPU-6050: калибровка и фильтр.**
   - Выполнить калибровку покоя (`imu.calibrate(2000,3)`), проверить уровень шума гироскопа/акселерометра; при вибрации от моторов — механическая виброразвязка TPU, программный LPF.
   - Начать с консервативных rate-PID (P меньше, D=0 или малый), затем повышать P и добавлять D по тесту «ступенька» на стенде.
3. **Моторы и ESC.**
   - Проверить направление вращения (X-квадроконфигурация M1 FR CW, M2 FL CCW, M3 RR CCW, M4 RL CW), холостой ход `MOTOR_IDLE=50`, отсутствие реверса.
   - На thrust stand снять тягу/ток на 400…900 единиц, найти реальный hover throttle (ожидается не 500 из-за 4S/массы); скорректировать `NAV_HOVER_THROTTLE` и `throttle`-таблицу.
4. **ToF и бампер.**
   - Проверить каждый канал на известных дистанциях (100/300/450/1000 мм), оценить шум/выбросы, при необходимости подстроить `d0`, `k`, `MAX_DEG`, фильтр.
   - Проверить реакцию «виртуального бампера» в воздухе на привязи.
5. **Камера и зрение.**
   - Снять реальные кадры при целевом освещении, пересчитать HSV-пороги и площадь/confidence для QVGA; проверить `dist_mm` по известным дистанциям.
   - Замерить реальную задержку кодирования JPEG и достижимый FPS; выставить `CAM_AUTONOMOUS_FPS/QUALITY`, `track_fps/quality`. Если `28 FPS` не держится — снизить до 15–20 FPS и/или quality 10–14.
   - Если используется серверный YOLO — проверить инференс на GPU/CPU, добавить реальные кадры в датасет и дообучить.
6. **Батарея 4S.**
   - Откалибровать делитель `10к/1.8к` (ADC → мВ), выставить `BATTERY_CRITICAL_MV = 13200`, warning = `14000`; проверить под нагрузкой (просадка 4S до 13.2 В под пиком — норма).
   - Настроить логику `EMERGENCY_LAND` по новому порогу.
7. **Радиоканал.**
   - Замерить RSSI ESP-NOW на расстояниях и через стены, оценить потери пакетов на 15 Гц; при необходимости поднять TTL/периоды, проверить ретрансляцию в «тупике».
   - Проверить реальные окна failsafe (`200 мс` автономия, `2000 мс` полная потеря) с учётом Wi-Fi задержек.

### 4.3 Чек-лист перехода от 3D-симулятора к первому реальному запуску

**Этап A — стенд без винтов («холодный» тест):**

- [ ] Прошивки `firmware/fc` и `firmware/cam` собраны и залиты; логи `Serial` без ошибок.
- [ ] I2C-устройства найдены: `MPU-6050 0x68`, `5× VL53L1X 0x30–0x34`; все 5 ToF дают адекватные дистанции.
- [ ] ESP32-CAM инициализирует OV2640, `edge_cv.begin()` успешен (PSRAM ок), JPEG-поток доходит до сервера, HUD показывает кадр и телеметрию.
- [ ] Проверены направления моторов (без винтов), ESC инициализирован, PWM/DShot корректен, `MOTOR_IDLE` безопасен.
- [ ] Проверена полярность/делитель 4S, выставлены `BATTERY_CRITICAL_MV=13200`, warning `14000`.
- [ ] Проверена связь UDP 5600/5601/5602, сервер видит борт, `ControlPacket` приходит, arm/disarm/estop работают.
- [ ] Проверена потеря связи: отключение сервера → через 200 мс борт попадает в `AUTONOMOUS_SWARM` (без моторов/на стенде видно по телеметрии), полная потеря → `EMERGENCY_LAND`.
- [ ] MPU-6050 откалиброван в покое; проверен знак осей roll/pitch/yaw относительно команд.

**Этап B — на привязи (tether) с винтами, защитные очки/сетка:**

- [ ] Моторы и винты направлены верно; на тяге нет резонанса/перегрева.
- [ ] Подтверждён реальный hover throttle; плавный подъём без раскачки.
- [ ] Проверены каскадные PID на малых углах (roll/pitch ±5–10°), отсутствие автоколебаний от вибраций.
- [ ] Проверен виртуальный бампер: поднесение руки/стены к дакту вызывает корректное отталкивание, не перерегулирование.
- [ ] Проверена работа серверного канала управления и бортовой автономии в `AUTONOMOUS_SWARM` (на привязи).
- [ ] Проверена батарея под нагрузкой: напряжение не проваливается ниже critical, срабатывает предупреждение.
- [ ] Проверены failsafe-сценарии на привязи (loss server, loss ESP-NOW, E-stop).

**Этап C — первое висение в помещении (низкая высота, страховка/сетка):**

- [ ] Помещение свободно, зрители вне зоны, огнетушитель/страховка, защитные очки.
- [ ] Первое висение на высоте 20–40 см в `SERVER_GUIDED`, с ручным контролем, затем `AUTONOMOUS_SWARM`.
- [ ] Проверена стабилизация высоты по нижнему ToF (`350/500/650` мм для эшелонов) в реальных условиях.
- [ ] Проверены удержание цели в центре кадра и подход на дистанцию 0.6 м (`distance_target_mm=600`), плавность без перерегулирования.
- [ ] Проверены уклонения от стен в коридоре (1.5–2 м), касания дачтов допустимы на малой скорости.
- [ ] Проверены показатели: FPS камеры, задержка управления, отсутствие потерь пакетов, температура ESC/моторов.
- [ ] Проведён контролируемый Blackout Test (клавиша/скрипт) на малой высоте с готовностью немедленного E-stop/посадки.
- [ ] Только после успешного одиночного висения — переход к 2–3 бортам на разных высотах с увеличенной дистанцией.

### 4.4 Формулы и контрольные значения для стенда

- **Постоянная времени/задержка петли:** суммарная задержка `T_loop = T_cam_capture + T_jpeg + T_udp + T_infer + T_ctrl + T_uart + T_fc`. В симуляторе `T_jpeg/T_udp/T_infer ≈ 0` (модель мгновенная), на железе доминируют JPEG (~15–50 мс) и Wi-Fi/UDP (~5–20 мс). При `T_loop > 100 мс` снижайте полосы PID и целевую скорость.
- **Запас тяги:** `T/W = 4·T_max / (m·g)`. Для уверенного висения и маневра ориентир `T/W ≥ 2.0`; при 4S и реальной массе пересчитайте `hover_throttle = 500 · (W / T_max_total)` при линейной аппроксимации.
- **Единицы управления сервером:** при `control_angle_mode=false` (rate-режим) сервер шлёт `roll/pitch` в 0.1°/с и `yaw_rate` в 0.1°/с; при `true` (angle) — в 0.01°. Проверяйте соответствие реальной прошивке после смены режима.
- **Дистанция по камере:** `d_mm = f_px · W_mm / bbox_w_px`, где `f_px = 250` для QVGA (симулятор/`edge_cv.cpp`) и `500` для VGA; на реальном OV2640 `f_px` зависит от разрешения и фактического FOV — замеряйте по эталону на известных дистанциях.

### 4.5 Перенос обученных политик в прошивку (`export_to_firmware.py`)

> Экспортёр переносит в FC только политики формата `3×10` (combat и
> `solo_pvo_*`); racing (`3×12`) и evasion (`4×15`) сохраняются в
> `sim/models/cycle/policy_*.npz` для симулятора и в прошивку не попадают.

Обучение (`train_all_cycle.py`, CEM) оставляет по каждому сценарию линейную
политику `3×10` в `sim/models/cycle/policy_<scenario>.npz` и
`models/policy_{guided,autonomous}.npz`; параметры роевой координации — в
`models/swarm_mind.npz`. Скрипт `tools/export_to_firmware.py`
превращает эти артефакты в исходники прошивки:

> **Облачное обучение (Kaggle, headless Linux).** Ноутбук
> `tools/kaggle/SWARM_Kaggle_Training.ipynb` клонирует репозиторий, ставит
> `sim/requirements-kaggle.txt` (`pybullet`, `numpy`,
> `opencv-python-headless`, `Pillow`), параллелит CEM-роллауты через
> `sim/train_all_cycle.py --workers N` (`multiprocessing.Pool`, по одному
> `p.DIRECT` PyBullet на процесс, один BLAS-поток на воркер; результаты
> идентичны `--workers 1`), обучает зрение/CNN, экспортирует веса и пакует
> артефакты.  Бортовые CNN — крошечные 16×16 NumPy-модели без PyTorch/CUDA,
> поэтому GPU T4 не используется; ускорение даёт только CPU-параллелизм
> (на TPU VM 96 vCPU можно поднять `--population/--workers` до 24).  В
> headless-режиме `pybullet.GUI` и `cv2.imshow` не вызываются: GUI есть только
> у `--show`/`--fpv-wall` с fallback на `p.DIRECT`/отключение FPV-стены.

```bash
python3 tools/export_to_firmware.py --list        # что доступно: сценарий/поколение/val_reward
python3 tools/export_to_firmware.py               # экспорт + верификация
python3 tools/export_to_firmware.py --only assault_autonomous,hunt_autonomous
```

Что генерируется / используется:

| Артефакт | Назначение |
|---|---|
| `firmware/fc/src/trained_policy_data.h` | **генерируется**: веса всех обученных политик, метаданные (сценарий, режим, поколение CEM, `val_reward`, локация) и контрольная сумма FNV-1a матрицы весов |
| `firmware/fc/src/trained_policy.h/.cpp` | рантайм: `trainedPolicyFeatures()` (нормализация 10 признаков) + `TrainedPolicy::apply()` (выходы `v_fwd`, `v_right`, `yaw_rate` и наклоны `pitch/roll`); **зеркало** `sim/policy_runtime.py` |
| `firmware/fc/src/autonomous_nav.h/.cpp` | `AutonomousNav::enableTrainedPolicy()/setTrainedPolicy(name)`: в `AUTONOMOUS_SWARM` вместо ручного wall-follower используется обученная политика; газ (высота) и виртуальный бампер — те же, что в симуляторе |
| `firmware/fc/src/main.cpp` | на старте выбирается политика по умолчанию (`assault_autonomous`) и печатается в `Serial`; макросы `FC_USE_TRAINED_POLICY=0` (отключить) и `FC_TRAINED_POLICY_SCENARIO="hunt_autonomous"` (другая политика) |
| `firmware/cam/include/swarm_tuned_params.h` | **генерируется**: `swarm_mind.npz` → `SWARM_TUNED_*` (радиус сенсора, период сообщений, TTL контактов, веса стоимости/срочности, гистерезис, RTB-порог) + пересчёт порогов на 4S (`…_MV_4S`, 14500/14000/13200 мВ) |
| `sim/models/export/deploy_manifest.json` | **не в git**: провенанс экспорта — откуда взяты веса, поколение, val_reward, контрольные суммы |

Признаки политики (общие для симулятора и прошивки, `FEATURE_NAMES`):
`t_fwd`, `t_right` (вектор цели в связанных осях / 4 м), `v_fwd`, `v_right`
(скорость / 1.5 м/с), `front_block` (`(1200−d)/1200`), `side_bias` (`(L−R)/2`),
`yaw_err` (`/60°`), `alt_err` (`(500−down)/500`), `chase`, `bias=1`.
Выходы зажимаются ровно как в симуляторе: `v ±1.8 м/с`, `yaw ±70°/с`,
`pitch = clamp(−9·v_fwd, ±14°)`, `roll = clamp(9·v_right, ±14°)`.

**Верификация (`--verify`, по умолчанию включена).** Скрипт компилирует
`trained_policy.cpp` (и `autonomous_nav.cpp` со стабом `Arduino.h`) для хоста,
прогоняет 240 детерминированных входов через C-рантайм и сравнивает с
`policy_runtime.py` (на текущем экспорте: расхождение признаков ≤ 1.3e-7,
выходов ≤ 3.3e-5), а также сверяет FNV-1a контрольные суммы весов из
заголовка. Только после успешной верификации экспорт считается состоявшимся.

**Прошивка и проверка на реальном борту (проверено на ESP32-WROOM, CP2102):**

```bash
pio run -d firmware/fc                                       # сборка (включая trained_policy.cpp)
pio run -d firmware/fc -t upload --upload-port /dev/cu.usbserial-0001
pio device monitor -p /dev/cu.usbserial-0001 -b 115200       # или любой serial-терминал
```

Ожидаемый лог при старте (плата без подключённых IMU/ToF):

```
[FC] boot
[FC] drone_id=28
[IMU] WHO_AM_I read failed
[FC] IMU init/calibration FAILED -> ERROR state
[FC] trained nav policy: assault_autonomous (gen 57, weights 0xBFFF9548)
[TOF] ch0 addr=0x30 FAILED ...
```

Строка `[FC] trained nav policy: ... (gen N, weights 0x........)` подтверждает, что
на MCU загружена именно экспортированная политика: контрольная сумма должна
совпадать с `TRAINED_POLICY_DEFAULT_INDEX` в `trained_policy_data.h` /
`deploy_manifest.json`. Если ToF/IMU не подключены, FC остаётся в `ERROR` —
это штатно; отправка `HELP` в терминал проверяет UART-парсер команд стенда
(`[CMD] BENCH ON | BENCH OFF | MOTOR ...`). При обрыве/шуме на 921600 baud
повторите upload (ошибка `Invalid head of packet` в конце — транзиентная,
образ уже записан) или снизьте `upload_speed` в `firmware/fc/platformio.ini`.

**Ограничения переноса (важно при первом запуске на железе):**

- На борту нет оценки скорости (`v_fwd/v_right`) — признаки подаются как 0;
  в симуляторе политика обучалась с реальной скоростью. После обкатки
  рекомендуется добавить оценку скорости (IMU/оптический поток) и переобучить.
- Вектор цели (`t_fwd/t_right`, `yaw_err`, `chase`) заполняется в `main.cpp`
  из shared-vision (`SwarmMissionPacket.target_rel_cm`, body-frame) или
  радарного перехвата (`RadarInterceptPacket`); при отсутствии цели
  политика работает как реактивный контур обхода стен по 5×ToF.
- Политики обучены на синтетической физике (масса 420 г, T/W≈2, тяга
  линейна). В таблице 4.1 параметры, требующие стендовой донастройки, остаются
  в силе; первый полёт с политикой — только на привязи (этап B чек-листа 4.3).
- Отдельный «dead-hand» и hunting-сценарий (`hunt_autonomous`) — та же
  линейная политика; выбор политики задаётся `FC_TRAINED_POLICY_SCENARIO`.

---

## 5. Быстрый справочник команд

```bash
# Проверка симулятора без сервера (headless CI)
cd sim && source .venv/bin/activate
python sim_runner.py --drones 3 --maze labyrinth_1 --headless --duration 20 --standalone

# Полный стенд: сервер classic + 3 дрона
# Терминал 1
cd server && python main.py
# Терминал 2
cd sim && source .venv/bin/activate
python sim_runner.py --drones 3 --maze labyrinth_1

# Полный стенд с YOLO
cd server
SWARM_VISION_MODE=yolo SWARM_YOLO_MODEL=models/target_yolov8n.pt \
SWARM_YOLO_CONF=0.35 SWARM_YOLO_IMGSZ=640 python main.py

# Стресс blackout + строгий failsafe (5 дронов)
cd sim
python sim_runner.py --drones 5 --maze labyrinth_2 --espnow-range 5.0 \
    --strict-failsafe --csv-log blackout.csv

# Метрики поиска и касаний
python sim_runner.py --drones 3 --maze labyrinth_1 --headless --duration 90 \
    --csv-log search.csv
```

---

*Документ синхронизирован с текущими константами `sim/virtual_drone.py`, `swarm_radio.py`, `maze_builder.py`, `firmware/fc/src/{autonomous_nav,tof_array,pid_mixer}.{h,cpp}`, `firmware/cam/src/edge_cv.{h,cpp}` и `server/{config,vision_engine,swarm_coordinator}.py`. При изменении этих констант обновляйте соответствующие таблицы раздела 4.*
