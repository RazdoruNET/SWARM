# SWARM 3D SITL — PyBullet simulator

> Project website: https://dedswarm.ru/

A software-in-the-loop simulator for the SWARM micro-UAV project. It speaks
the real binary UDP protocol from [`../shared/protocol.py`](../shared/protocol.py)
and works with the unmodified [`../server`](../server) server.

## Install

```bash
cd sim
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
# Install NumPy/OpenCV first: PyBullet detects NumPy at build time and
# compiles getCameraImage with fast NumPy buffers (`isNumpyEnabled()==1`).
pip install numpy opencv-python
pip install -r requirements.txt
```

> **Headless Linux / Kaggle:** install `pip install -r requirements-kaggle.txt`
> (`pybullet`, `numpy`, `opencv-python-headless`, `Pillow`; no PyTorch/CUDA).
> The simulator needs no display in `p.DIRECT` mode; see
> `tools/kaggle/SWARM_Kaggle_Training.ipynb` for the full cloud training
> notebook (headless + `train_all_cycle.py --workers N`).

> On very new macOS/Xcode toolchains the PyBullet sdist can fail building
> `examples/ThirdPartyLibs/zlib/zutil.c` because of its old `fdopen` macro.
> Remove the `#define fdopen(fd, mode) NULL` block from `zutil.h` in the
> unpacked sdist (macOS libc provides `fdopen`) and run
> `pip install . --no-build-isolation` from that directory. The helper
> [`tools/install_macos.sh`](../tools/install_macos.sh) automates this workaround.

## Procedural scenes

`--maze` selects the environment.  With the default `--maze random` (or any
scene name without an explicit seed) the simulator picks a new random seed
every run, so every launch produces a different layout:

| `--maze` | Scene |
|---|---|
| `random` (default) | Random scene type + random seed |
| `labyrinth_1/2/3`, `testing_arena`, `seed:N` | Indoor maze presets |
| `apartment` | Flat with several rooms, hallway and furniture |
| `stairwell` | Stairwell shaft with flights, landings, elevator doors |
| `entrance` | Apartment-building entrance hall (mailboxes, columns, bench) |
| `outdoor` | Fenced yard with trees, benches and bushes (no ceiling) |
| `parking` | Open-air parking lot with parked cars, bay lines, lamps, trees |
| `underground_parking` | 200×200 m underground parking: two car halls (sections A–D) split by a column line, parked cars, five north utility rooms, three attack entry directions (W/E/S) |

You can force a reproducible layout with `--maze apartment:1234` (any scene
name followed by `:seed`) or `--maze-seed 1234`.

## Two-regime swarm series training (`train_modes.py`)

Trains the onboard defense policy separately for the two combat regimes with
**4 drones** by default (one of each role) across six different conditions (scene, attacker count, speed,
head-start):

* `guided` - mothership ONLINE (central planner + onboard policy);
* `autonomous` - mothership UNAVAILABLE but the alert/target exists
  (dead-hand sortie: `SwarmMind` ESP-NOW consensus + onboard policy).

```bash
python train_modes.py --mode both --generations 5 --population 8 --episode-seconds 8
```

Artifacts: `models/policy_guided.npz`, `models/policy_autonomous.npz`,
`models/modes_guided_history.csv`, `models/modes_autonomous_history.csv`,
`models/modes_training_results.csv` (prior vs trained per condition).
`sim_runner.py` auto-selects the regime policy (`--policy-guided`,
`--policy-autonomous` override; `--policy` is the shared fallback) and swaps it
when `H`/dead-hand switches the mothership on/off.

### Continuation (fine-tuning) instead of training from scratch

`train_modes.py` saves a checkpoint after every generation
(`models/checkpoint_guided.npz`, `models/checkpoint_autonomous.npz`) and
appends to the history CSV.  The **next launch automatically continues the
previous session**: it restores the CEM mean/sigma/best weights and the
generation counter from the checkpoint (or, if only a previous
`policy_*.npz` exists, fine-tunes from those weights and continues the
generation numbering).  New results are appended to the same history.
Use `--fresh` to explicitly ignore previous state and train from scratch.

## Continuous all-scenario training cycle (`train_all_cycle.py`)

`train_all_cycle.py` runs **forever** (until the process/window is closed) and
cycles through every training scenario one after another, changing the
location every `--location-seconds` (default **1800 s = 30 min**):

1. `assault_guided` — building-defence assault, mothership guidance;
2. `assault_autonomous` — same assault in dead-hand mode (SwarmMind, ESP-NOW);
3. `assault_fire` — assault under enemy gunfire (`--shooters 2`, evasion on);
4. `assault_payload` — assault with the pyrotechnic toss payload;
5. `hunt_guided` — patrol/hunt vs armed mannequins (guided);
6. `hunt_autonomous` — patrol/hunt in dead-hand mode;
7. `pvo` — **PVO is a swarm function/mode**, not a separate drone type: the same standard `VirtualDrone` swarm airframes switch to PVO mode (`SwarmMind.update_pvo`, `PvoSwarmScenario`) and ram inbound attack drones along BFS blocking routes; spent airframes relaunch from their normal slot after `respawn_s`; CEM-tunes 8 swarm-PVO parameters (`lead_gain`, `pitch_lead_gain`, `align_cone_deg`, `respawn_s`, `interceptor_speed`, `turn_rate_dps`, `intercept_radius_m`, `priority_weight`); saves `checkpoint_pvo.npz` / `policy_pvo.npz`;
8. `solo_pvo_onboard` — one drone PVO vs fibre-optic/short-range attackers using onboard mag + vision + acoustic; **ramming only** (no pyro/shock), blocking-cell BFS interception, contact radius 0.48 m, sequential attackers so the single interceptor can cover every approach;
9. `solo_pvo_perimeter` — the same with joint Perimeter multi-post magnetic fixes, ramming only;
10. `mag_detector` — CEM training of onboard/perimeter detector thresholds (`models/mag_tuned.json`);
11. `evade_drone` — counter-attack against attack drones (charge + ram, aerobatic jink) via magnetic/visual/acoustic sensor fusion;
12. `evade_melee` — counter-attack against sticks, clubs, pipes, stones/bricks, fists and legs (dodge the swing, ram the attacker);
13. `race_maze` — high-speed maze racing with variable weight 420–700 g and outdoor weather.

Locations rotate through `apartment → stairwell → entrance → outdoor →
parking → labyrinth_1 → labyrinth_2 → underground_parking`.  Every location is
expanded with a per-scene `scale` (1.5× for the first five, 1.6× for the two
labyrinths, 1.1× on top of the 200×200 m underground parking hall) and the
cycle trains a **4-drone swarm that starts unloaded** — every drone is a
plain rammer until it lands on the forward **loadout base** (green pad at the
launch/defended core) and takes a payload.  Per match the base holds a fixed
stock: **1 coilgun (3 shots)**, **3 pyrotechnics** and **1 taser (15 electric
strikes)**.  `assign_mixed_roles` remains available for explicit/manual role
overrides (one ram/shock/emag/pyro); the training autopilot uses
`assign_unloaded_swarm`.  It fights 7–12 human attackers plus
1–3 quadruped robot dogs with back-mounted automatic rifles, with 2–3 human
shooters.  The appended
`dog_assault` scenario runs a dedicated squad (3 humans + 4 robot dogs).  The
`underground_parking` entry keeps the long assault head-start, hunt spawns
around the launch pad and 70 s PVO episodes so the radar tracks waves across
the large hall.  Each scenario keeps its own CEM search state
(mean/sigma/best) and a validation-protected policy; `assault_guided` and
`assault_autonomous` also update the canonical `models/policy_guided.npz` /
`models/policy_autonomous.npz` when the new mean is not worse on a held-out
episode of the current location.  Every generation logs `train best/mean`,
`val new/cur`, `ACCEPT/keep` and the episode metrics (hits, breaches, flags,
walls, gun hits, pyro hits, PVO intercepts) plus the combat-realism counters
`drone_losses`, `flashbangs`, `smokes`, `staggered`, `shock_zaps`,
`emag_shots/emag_hits`, `enemies_dead/enemies_fled` and `victory`.

**Enemy durability and morale.** Human attackers rout (`[ROUT]`, `fleeing`,
no longer a threat, run to the farthest exit) after **4–5 drone hits**; robot
dogs have no morale and are destroyed (`[KILL]`, `dead`) after **9–10 hits**.
Hit thresholds are assigned per enemy in those ranges.  Loadout lifecycle:
the **coilgun** (`emag`) fires **3 shots** from a ~4.2 m stand-off; its
hypervelocity round counts as **5 hit equivalents**.  After the third shot the
drone either commits to a one-way **kamikaze ram** (when a target is within
2 m or no stock remains) or returns to base to swap its loadout.  The
**taser** (`shock`) carries **15 charges** (range 3.5 m, 3 hit equivalents per
zap, 1.5 s cooldown); the **pyrotechnic** charge uses the toss/detonation
attack and counts as 3 hit equivalents per enemy in the blast.  Landing on
the base installs the next stock item; an unloaded drone with stock left
returns to base unless a threat is already inside 5 m of the core.  Moving
the drone off the pad and re-arming is visible in the HUD (`base[...]`,
`picked=`, per-drone `RAM/COIL#/TAZ#/PYRO/KAMI` labels).

`--stop-on-victory` stops the cycle once every selected combat/PVO scenario
has recorded `victory=1` (all hostile attackers dead/routed/surrendered and at
least one drone still alive; PVO: zero impacts with the wave intercepted;
solo PVO: zero breaches with an intercept).  `--scenarios key1,key2` restricts
the cycle to selected scenarios.

**Crash-safe persistence (survives even a hard kill / power loss):** after
*every* single generation the script atomically replaces (write tmp → fsync →
`os.replace`) the CEM checkpoint (`models/cycle/checkpoint_<scenario>.npz`),
the scenario policy (`models/cycle/policy_<scenario>.npz`), the canonical
policy (when improved) and `models/cycle/cycle_state.json`, and appends +
fsyncs one row to `models/cycle/cycle_history.csv` (a truncated last line from
a hard kill is repaired automatically on the next start).  The next launch
resumes from the stored `scenario_idx`, `location_idx` (with wall-clock
location rotation), `total_steps` and per-scenario generations — no completed
generation is ever lost.  `SIGINT`/`SIGTERM` abort the in-flight episode and
exit cleanly; `kill -9`/window close keeps everything completed so far.

```bash
python train_all_cycle.py                      # infinite; 30 min per location
python train_all_cycle.py --location apartment --episode-seconds 10 \
    --scenarios assault_guided,assault_fire,pvo --stop-on-victory
python train_all_cycle.py --workers 4 --population 6   # parallel CEM rollouts (headless)
python train_all_cycle.py --workers 0          # 0 = all CPU cores, headless only
python train_all_cycle.py --show               # + PyBullet viewer window with HUD
python train_all_cycle.py --population 6 --elites 2 --episode-seconds 8
python train_all_cycle.py --location underground_parking --until 10:00 \
    --location-seconds 0 --episode-seconds 20  # one scene, all 7 scenarios, stop at 10:00
python train_all_cycle.py --fresh              # reset cycle state and start over
# stop: Ctrl+C / SIGTERM / close the viewer window / kill -9 — state is on disk; rerun to resume
```

**Parallel rollouts (`--workers`) / Kaggle.** In headless mode the CEM
candidate episodes and the three validation episodes are evaluated in a
`multiprocessing` pool (`--workers N`; `0` = `os.cpu_count()`).  Every worker
runs its own `p.DIRECT` PyBullet client with one BLAS/OpenMP thread; the
results are identical to `--workers 1` (same seeds and candidate order) and
`--show` forces `--workers 1`.  On Kaggle Notebooks use
`tools/kaggle/SWARM_Kaggle_Training.ipynb` and
`sim/requirements-kaggle.txt` (headless Linux: `pybullet`, `numpy`,
`opencv-python-headless`, `Pillow`).  The on-board CNNs are tiny 16×16 NumPy
models (no PyTorch/CUDA), so GPU T4 is not used; the speed-up comes from CPU
workers.

**All scenario × location videos (`tools/record_all_training_videos.py`).**
Records 1600×900@20 fps clips for every scenario in `SCENARIOS` (`assault_*`,
`hunt_*`, `dog_assault`, `pvo`, `solo_pvo_*`, `mag_detector`, `evade_*`,
`race_maze`) on every location in `LOCATIONS`. Combat/PVO fights run until
victory or defeat (bounded by `--max-duration`, default 120 s) with no
fixed-length padding; non-combat scenarios use `--duration` (default 30 s).
The camera follows the active swarm/action with small hollow markers, offset
captions and `--zoom` (default 0.78; wide overview showing ~90% of the scene; smaller is closer, larger is wider);
trained policies are loaded from `models/cycle/policy_<scenario>.npz`. Output goes to
`sim/recordings/all/training_<scenario>__<location>.mp4` with
`batch_report.json` and per-clip logs. `tools/record_all_after_cycle.sh <pid>`
waits for a running training cycle to exit and then starts the batch.

The camera supports `--views top,iso,side,reverse` (default `top`): the base
file name is kept for the top-down view and extra views are written as
`training_<scenario>__<location>__<view>.mp4` (`mag_detector` only records the
instrument view).  The frame banner shows the active view name.

```bash
python tools/record_all_training_videos.py --workers 4
python tools/record_all_training_videos.py --views top,iso,side --workers 4
python tools/record_all_training_videos.py --scenarios dog_assault,race_maze \
    --locations apartment,outdoor --duration 10 --workers 2 --force
```

**Live visualization (`--show`).** Opens two windows:

* **PyBullet 3D window** — top-down full-map camera (ceiling hidden, PyBullet
  debug panels hidden for a clean full-window map) with native free camera
  movement (left-drag rotate, right-drag pan, wheel zoom). The camera is preserved
  across episodes in the same location and re-fitted only when the scene
  changes. With `--workers > 1` the CEM candidates/validation rollouts run
  headless in worker processes and the window replays the **generation
  result** (the selected/kept policy) of every generation;
* **shared vision overlay** — in the 3D scene every drone's forward camera
  cone is drawn with its colour, and the fused `SharedVisibility` coverage map
  of all FOV+LOS views is drawn on the floor (blue = seen by one drone,
  green = seen by at least two). A live `SHARED VISION | cov X/Y (%) | D1:n
  D2:n ...` line and the current episode `SCORE` are shown both as a 3D
  caption on the map and in the FPV wall HUD;
* **`SWARM TRAIN VIEWER` (OpenCV FPV wall)** — live first-person OV2640 view
  of *every* drone in a tile grid (each tile labelled `D<n> FPV`, speed,
  altitude, `FIGHT!` when the drone is counter-attacking under fire) plus a
  HUD text panel: scenario/location/generation/stage (CANDIDATE k/N, VALIDATE
  NEW/CURRENT, FINAL RESULT ACCEPTED/KEPT), real-time episode `SCORE` and sim
  time with episode counters (hits, breaches, flags, walls, gun hits, pyro
  hits, or PVO intercepts/impacts for the pvo stage), shared-vision coverage,
  train best, step/scenario/location indexes, camera hints and the countdown
  to the next 30-minute location rotation.

Closing either window stops the cycle safely and saves state; without
`--show` the cycle runs headless.  Scene construction on the GUI client is
done with rendering disabled (~5× faster body creation), so an 8 s training
episode plays in roughly real time; FPV tiles are rendered round-robin with
the TinyRenderer and the wall refreshes ~3 times per second.

**FPS / speed tips.** PyBullet user-debug lines/texts flush the macOS renderer
(~25-80 ms each), so the shared-vision overlay is drawn as one batched point
cloud at 2 Hz and a single score/vision caption at 1 Hz. For maximum viewer FPS
run `train_all_cycle.py --show --no-fpv-wall`: the OpenCV FPV tile wall (its
TinyRenderer + `cv2.imshow` are the heaviest part) is disabled while the 3D
map, vision cones/coverage points and the score/vision caption remain. For
fast training while still watching the map, combine it with parallel rollouts:
`train_all_cycle.py --show --no-fpv-wall --workers 0` — CEM candidate/validation
episodes are evaluated headless on all CPU cores and the GUI viewer replays the
accepted policy of each generation (plus the selected PVO tuning).

Artifacts: `models/cycle/cycle_history.csv`, `cycle_state.json` (includes PID
and current scenario/location), `checkpoint_*.npz`, `policy_*.npz`; the console
log can be redirected (`> models/cycle/cycle.log 2>&1`, already ignored by
git).

## Dead hand: autonomous swarm without the mothership

The combat sortie has a "dead hand" failsafe for the case when the mothership
(ground station / central planner / server link) goes offline while the
mission is already running.  In dead-hand mode the swarm keeps fighting with
no central guidance, using only onboard sensors and ESP-NOW:

* every drone latches `dead_hand` (`VirtualDrone.force_dead_hand`), broadcasts
  `BEACON_FLAG_DEAD_HAND` and switches role to autonomous;
* `swarm_intellect.SwarmMind` runs distributed combat coordination:
  - ESP-NOW state messages (reachability = RSSI/range model of `SwarmRadio`)
    with locally detected threat contacts, current claim, leader vote and
    battery; contacts are flooded hop-by-hop through the mesh;
  - deterministic distributed target auction: each drone bids its BFS path
    length (urgency bonus for attackers close to the core, claim hysteresis),
    conflicts resolved by `(bid, drone_id)`;
  - leader election (lowest id among connected armed drones) for reporting
    and conflict resolution;
  - sector combat air patrol when no threats are known (each drone sweeps its
    own maze sector with the onboard 5x ToF navigator);
  - **attack-first DRT layer** (`resilient_tasking.py`): per-drone signed
    `MissionLease` (epoch/sector/backup sector/altitude layer/TTL), hysteresis
    degradation levels `D0..D4`, FSM `EXECUTE_TASK → ENGAGE →
    SEARCH_LOST_TARGET` with `EVADE` overlay.  Low battery defaults to
    `RETURN_TO_CHARGE` (`RTB`/`CHARGE`); operator lease override `LAST_PASS`
    keeps attacking (`D3`). Only a physically incapable airframe (`D4`)
    lands.  When the 2.4 GHz band is jammed, `SwarmRadio.resilient_link_ok`
    falls back to IR line-of-sight for swarm messages; the sector of a lost
    drone is taken over by the next healthy drone in a deterministic ring;
  - white-flag protocol: a surrendered attacker is inspected from standoff
    distance with the onboard MLP detector, then released from the claims.

Trigger / demo:
* hotkey `H` in the PyBullet window toggles mothership offline/online;
* `python sim_runner.py --dead-hand` starts directly in dead-hand mode;
* `python sim_runner.py --dead-hand-at 6` runs guided assault for 6 s, then
  cuts the mothership and lets the swarm finish the fight on its own;
* in `--server` mode, `H` blackholes `ControlPacket`s and latches dead hand;
  losing the server for > 1 s during a sortie (`DEAD_HAND_MS`) also triggers
  the dead-hand latch automatically.

The `raid_scenario.RaidScenario` + `tools/swarm_battle_real.py` demo replays
the battle story on the real stack: the swarm is guided by the mothership
node (central control node) until an intruder shoots the node down, then the
swarm continues the fight on the dead hand above (recordings:
`recordings/raid_real_*.mp4`).

Combat training for the swarm-intellect parameters:
`python train_combat.py --generations 3 --population 5 --episode-seconds 10`
guides the swarm for `--switch-seconds`, then triggers dead hand and scores
`15*intercepted - 25*breaches - 0.3*wall_touches + 20*white_flags_recognized`;
the best configuration is saved to `models/swarm_mind.npz`
(`models/combat_training_history.csv`).

## Optional pre-deployment map setup

The floor map is an optional one-time procedure performed once during
installation/setup — it is deliberately separate from threat response. Run:

```bash
python sim_runner.py --map-setup --maze labyrinth_1 --headless --map-timeout 60
```

The swarm sweeps the scene without opponents, saves the observed cells and
sector assignment to `models/maps/<maze>_<seed>.json` (`--map-file PATH` to
override, `--map-coverage`/`--map-timeout` to tune) and exits. Later sorties
load that map automatically (`premap=1` in the `SWARM-MIND` summary) and do
not run a mapping phase — combat reacts immediately using known corridors,
walls and sectors. Use `--no-map` to ignore a saved map.

## Screenshots gallery

`tools/capture_screenshots.py` runs the assault scenario in every procedural scene and
renders 1280x720 captures: operator top view (transparent ceiling),
third-person chase and onboard FPV; plus contact sheets:

```bash
python ../tools/capture_screenshots.py --size 1280x720 --out-dir screenshots
```

Outputs in `screenshots/`: `<scene>_{top,third,fpv}.png` for `apartment`,
`stairwell`, `entrance`, `outdoor`, `parking`, `labyrinth_1` and overview
sheets `operator_overview.png`, `chase_overview.png`, `fpv_overview.png`.

## Observer camera

`--camera-mode` (default `top`) or hotkey `V` cycles three views:

* `top` - bird's-eye view of the whole scene; the ceiling is hidden for the
  observer (its collision stays solid for the drones), so the whole layout is
  visible from above;
* `third` - third-person chase camera behind the selected drone;
* `fpv` - first-person view from the selected drone's nose (15 deg up tilt).

Hotkey `C` cycles the observed unit (drone) in any camera mode.

## Quick start: opponents scene by default

Running the simulator without flags starts the **opponents scene**
immediately: 3 drones stand on the building core, armed mannequins are already
advancing on it (assault head-start ~35% of the route), random procedural
scene, top-down camera with transparent ceiling and the trained models loaded:

```bash
cd sim
python sim_runner.py
```

`--assault-headstart 0.0` makes attackers start from the far perimeter again;
`--maze apartment` / any scene name (or `scene:seed`) pins the layout.

## Run server + simulator (paired SITL)

Use `--server` (or `--no-opponents`) to disable the default opponents scene
and connect to `server` instead.

Terminal 1 (ground station, arm with `A` in the HUD window):

```bash
cd server
python main.py
```

Terminal 2 (swarm of 3 drones in `labyrinth_1`):

```bash
cd sim
python sim_runner.py --server --drones 3 --maze labyrinth_1
```

Standalone demo without the server and without opponents (drones arm
autonomously, QVGA camera):

```bash
python sim_runner.py --no-opponents --drones 3 --maze labyrinth_1 --standalone
```

### Training scenarios: drone swarm vs armed mannequins + white flag

The training branches default to a **swarm of 3 drones** (override with
`--drones N`, 1..5) running standalone without the server.  Drones fly through
the labyrinth, avoid walls (ToF virtual bumper) and ram only **armed**
mannequins.  Armed mannequins are solid (red torso + weapon); unarmed decoys
are visual-only (collision mask 0) and cannot be hit.  Target assignment is
coordinated over the shared guidance state so different drones intercept
different attackers.

Two behaviours are available:

* `--training` (patrol/hunt): all mannequins patrol the maze continuously
  along BFS paths between random cells;
* `--assault` (building assault): mannequins emulate an assault on the
  building core (the launch room, marked with a blue disc).  Attackers spawn
  at the far perimeter cells and advance along BFS paths toward the core.
  The swarm must stop the invasion and **hold the attackers back**.  A
  RAM/PYRO impact is now a physical collision: the drone bounces and pauses
  briefly, the human is pushed/staggered backwards along the impact vector and
  stays a live threat (he does not collapse or teleport).  Attackers that
  reach the core **destroy the mothership** (blue node is replaced by wreckage
  and fire, `breaches` increments once) and the surviving swarm automatically
  transitions to autonomous dead-hand mode (`SwarmMind`); the attacker then
  exfiltrates instead of being deleted.  `shock` airframes stun a human for
  1.7 s at short stand-off range, `scout` airframes stay at standoff and
  never ram, `pyro` airframes deliver the charge and `ram` airframes perform
  the high-speed intercept.  Defenders use direct no-hold intercept routes
  (`fast_intercept_waypoints`, 1.8 m/s, 0.2 s replan) instead of room-clearing
  waits, so they rush to meet attackers.  Defaults for `--assault`:
  `--drones 3 --mannequins 5 --armed-ratio 1.0 --mannequin-speed 0.7`.  Hotkey
  `R` restarts the waves and resets the counters.  On scenes with
  `entry_groups` (e.g. `underground_parking`) entries rotate through the
  directions round-robin (WEST/EAST/SOUTH); `--endless-enemies` disables
  automatic white-flag surrender.

One armed mannequin is the **white-flag** mannequin: when the drone closes
within `--surrender-distance` (default 2.0 m) it drops its weapon onto the
floor, becomes non-collidable and raises a white flag.  The drone aborts the
ram, holds a standoff and points its FPV camera at the mannequin; the onboard
white-flag detector (HSV achromatic blob + shape/area filter) must recognise
the flag.  Once recognised the mannequin is assessed as a non-threat and the
drone switches to the next armed threat; when none remain it switches to the
onboard `SWARM_TASK` autonomous maze exploration.  Press `W` to make the
nearest armed mannequin surrender manually.

```bash
python sim_runner.py                               # default: assault, attackers moving
python sim_runner.py --training --maze labyrinth_1 --mannequins 4 --armed-ratio 0.75
python sim_runner.py --assault --maze labyrinth_1 --mannequins 5
# Larger range (~5x area) with a 25-drone mixed-role swarm:
python sim_runner.py --training --dead-hand --drones 25 --maze apartment \
    --maze-scale 2.24 --ram-drones 10 --pyro-drones 8 --scout-drones 7 \
    --cam-fps 1
```

`--maze-scale` multiplies the grid dimensions (`2.24` ≈ 5× area). The
mixed-role swarm assigns each drone a `swarm_role`: `ram` (no payload —
uses the one-way ram sprint), `pyro` (carries the pyrotechnic charge and
performs the toss attack) or `scout` (explores/patrols and is never
assigned to attack a threat). Role counts can be set explicitly with
`--ram-drones/--pyro-drones/--scout-drones`; otherwise they split
automatically (≈40 % ram, 32 % pyro, rest scouts). `--cam-fps` caps the
simulated camera frame rate for large swarms. The HUD tile grid adapts to
the window aspect ratio (e.g. a tall window stacks tiles vertically).

**Ram sprint (one-way attack).** On the final straight leg the autopilot may
leave the 45° `ANGLE`-mode limit: when an armed mannequin is 0.6–5 m away,
inside a 15° forward cone and in clear line of sight (raycast drone nose →
torso), the drone tilts to **60°**, runs 100 % throttle and flies straight at
the target (`RAM-SPRINT` line in the log, `sprints=` counter). 60° is the
level-flight ceiling for T/W = 2 (`T_max·cos60° = mg`), which yields a
measured top impact speed of ~6.4–6.8 m/s (24.5 km/h, 9.7 J, momentum
2.85 kg·m/s) after ~2.6 m of run; hits on shorter runs are slower (e.g.
1.5 m → ~5.4 m/s). Every hit now logs `v=<m/s> E=<J>` and the console/CSV
show `hit_v=<last>/<max> m/s` (`last_hit_speed_mps`, `max_hit_speed_mps`,
`sprint_launches`). The sprint aborts if the target leaves the 35° cone, the
line of sight breaks or the drone leaves the 0.1–1.9 m altitude band.
`--no-ram-sprint` restores the old 1.6 m/s chase.

**Pyrotechnic payload / firecracker toss (`--payload pyro`).** Only available
when the special load is actually installed on a drone: a 60 g red cylinder is
attached under the CG (`--payload-drones N` limits how many drones carry it,
default all). The added mass lowers T/W from 2.0 to 1.75, so the drone flies a
dedicated delivery run instead of ramming:

1. outside a 0.6–5.5 m line of sight the normal chase is used; inside it the
   `PYRO-RUN` autopilot approaches straight at 30° tilt with a tilt/mass-aware
   altitude hold (≈1.1–1.3 m);
2. at ≤2.4 m, heading error ≤15° and speed ≥1.2 m/s the drone starts the
   **dead loop** (`PYRO-LOOP`): rate mode 700 °/s pitch loop (≈0.7 s, 350°
   accumulated, well past the 45° ANGLE clamp, power cut while inverted);
3. 0.22 s into the loop (≈+50° nose-up) the charge is released; its velocity
   is the drone velocity plus the loop throw (ω × r);
4. the charge detonates when within 0.9 m of an armed mannequin, on the
   floor/wall or after 2.5 s; the blast (1.6 m sphere, orange flash) hits all
   armed threats in range (`PYRO-HIT` / `PYRO-INTERCEPTED`) and the charge is
   spent; the drone finishes the loop and resumes normal guidance.

In headless verification the released charge landed 0.0–0.1 m from the target
with the default tuning; console shows `pyro=<detonations>/<hits>` and the CSV
adds `pyro_launches`, `pyro_detonations`, `pyro_hits`. Payload drones never use
the ram sprint, and the mode also works in dead-hand (mothership offline).

```bash
python sim_runner.py --payload pyro                  # all drones carry the charge
python sim_runner.py --payload pyro --payload-drones 1 --dead-hand
```

**Counter-attack under fire (`--shooters N`, "fight, not flight").** With
`--shooters N` the first N armed mannequins open 4-round gunfire bursts
(tracer lines, 0.11 s between shots, 1.5 s cooldown) at any drone in 14 m line
of sight. The gunner model extrapolates from a delayed observation (0.65 s
reaction delay + 0.24 m dispersion), so steady flight is led correctly while
sudden acceleration breaks the aim. Every round is checked against the actual
drone position: within 0.17 m it is a `[FIRE] HIT` (`gun_hits`) and removes 25
of the drone's 100 hull HP; four hits shoot the drone down (`shot_down`,
`drone_losses`, aircraft falls/disarms and is excluded from guidance), and
within 1.6 m it is detected as suppression. A burst opened at the drone also
raises a swarm-wide alert with the shooter coordinates.

The swarm **fights back** instead of fleeing:

1. **Dive below the line of fire.** Targeted drones use bidirectional reverse
   thrust (100% while height allows, 60% near the floor) and compute the
   braking point from the down ToF and current vertical speed, stopping at
   ~0.30 m above the floor without touching it.
2. **Role-based split.** `ram` + `pyro` form the low team; `shock` + `scout`
   and the remaining `pyro` form the high team (if a ceiling is usable).
3. **Low team** skims the floor below the gun line, weaves aerobatically,
   pops up at the final leg and rams / launches the pyro payload at the
   shooter.
4. **High team** climbs to the ceiling (25 cm standoff), rolls belly-up, uses
   reverse thrust to hold altitude **against the ceiling** (the body-down ToF
   now measures the ceiling), transits overhead with evasive roll/pitch jinks
   and descends behind the shooter (rear point opposite its weapon facing),
   enclosing the attacker together with the low team. Outdoor / low-ceiling
   scenes use the aerobatic high overfly fallback without the inverted hold.

The alert and the shooter focus are shared in both guided and dead-hand
(`SwarmMind`/ESP-NOW) modes; the counter-attack completes even if the firing
stops, then the swarm replies to the next shooter. `--no-evade` disables the
fire reaction for comparison, hotkey `F` toggles enemy fire at runtime, and
the status/CSV show `fire=`, `shots`, `gun_hits`, `evasions`, `losses`
(`gun_shots`, `gun_hits`, `evasions`, `drone_losses`).

**Robot dogs with automatic back rifles (`--robot-dogs N`, `robot_dogs`).**
Quadruped combat robots are armed threats that never surrender/raise a flag.
Their back-mounted rifle fires 6-round automatic bursts (1.1 s cooldown, 20
damage per hit); they move ~25 % faster than humans, can advance while firing,
and are heavier (rams push them only ~55 % as far). A flashbang blinds their
optical sight for ~2.1 s, electroshock stuns them, and a pyrotechnic blast can
disable them for 3 s before they reboot. The dedicated `dog_assault` scenario
and every cycle location include them (`robot_dogs` per location).

**Enemy hearing (`[HEAR] ... -> investigating`).** Humans hear drones up to
14 m, robot dogs up to 17 m, scaled by motor noise (`motors_actual` average)
and attenuated ×0.45 through walls. A heard drone becomes a sound target:
the enemy abandons its route/patrol, walks toward the last heard position
(replanning every 0.55 s while the sound persists and holding it for 1.4 s),
and resumes its objective when the sound disappears. Silent or shot-down
drones are not heard. Status reports `heard=` / `investigating=`.

**Enemy electronic warfare (`flashbangs`, `smokes`).** Squad members carry a
limited number of grenades (one flashbang per three armed men, one smoke per
four). A flashbang is now a **real thrown projectile**: it leaves the
thrower's hand, flies ballistically under gravity, bounces/rolls, and
detonates after a 1.05 s fuse (or on contact with a drone). The explosion has
a bright flash volume plus a blast impulse within 4.2 m that physically kicks
the copter (`VirtualDrone.apply_blast`: velocity change up to ~3 m/s with spin
and a short recovery pause, small damage inside 1.8 m). A smoke cloud obscures
optics for 6 s. During either effect `optics_available()` is false, FPV frames
are white/noisy and HSV/white-flag detection is disabled, while the drone
automatically falls back to ToF/IMU/local navigation
(`backup_sensors_active()`, `sensor_failures`, resilience status
`sensors_ok["optical"]=False`). The drone also runs an **anti-flash
countermeasure** with a 7 s cooldown that shortens its own blind window by
55 % (`flash_countermeasures`), and while blinded it keeps attacking via
**electromagnetic + swarm sensing**: `SwarmMind._em_detect` hears robot-dog
motor/controller emissions (strong) and human metal weapon signatures
(weaker) through smoke/darkness/walls, shares those contacts over the radio
mesh, and assigns targets without needing local optics. Effects expire
automatically and optics recover. Status/CSV report `flashbangs`,
`flash_explosions`/`booms`, `flash_pushes`/`push`,
`flash_countermeasures`/`cm`, `smokes` and blinded-drone counts. The same
fallback is implemented on the real hardware path: CAM detects sensor
whiteout (`frameIsFlashBlinded`), locks exposure/gain (`setAntiFlash`),
signals `CTRL_FLAG_OPTICAL_BLIND`, and FC continues counter-attack using
shared swarm target / radar / magnetic bearing (`[FC] optical blind ->
continue counterattack with EM bearing + swarm relay`).

**Air defence / ПВО (`--pvo`).** Training scenario `pvo` uses the **swarm
kamikaze PVO mode** (`sim/pvo_swarm.py`, `PvoSwarmScenario` +
`SwarmMind.update_pvo`): the same 4 standard swarm drones launch from the
launch room, take BFS blocking routes and ram enemy attack drones (contact
fuse, no gun/missiles); spent drones relaunch after a short reload.  PVO is
not a separate drone type: it is one of the swarm's functions/modes.  The
legacy turret/SAM benchmark remains available in
`sim_runner.py --pvo` via `air_defense.PvoScenario`: an AA/SAM complex next
to the defended core (blue marker in the launch room) detects waves of enemy
kamikaze drones (`--pvo-enemies`, default 4; red quads with an orange charge).
Enemy drones spawn at the far perimeter cells, follow BFS routes at 2.6–3.3
m/s through corridors and dive onto the core at 5.2 m/s; reaching it counts as
`IMPACT`. The PVO turret (radar + line-of-sight, `--pvo-range` default 26 m)
continuously tracks the inbound drone closest to the asset, slews its barrel
(220 °/s), leads the target and launches guided SAM interceptors (pure
pursuit, 22 m/s, 260 °/s turn, 0.75 m proximity fuse, 1.0 s reload). A new
wave spawns 3 s after the previous one is cleared. Open scenes (parking,
outdoor) are intercepted 16/16; in indoor apartments walls break radar lock
and some drones get through, which is realistic. Status/overlay show
`PVO mode=ACTIVE wave=.. enemies=.. missiles=.. fired=.. intercepted=..
impacts=..`; CSV adds `pvo_enemies`, `pvo_intercepts`, `pvo_impacts`; hotkey
`R` restarts the waves.

```bash
python sim_runner.py --pvo --maze parking --pvo-enemies 4
python sim_runner.py --assault --maze apartment --shooters 2
python sim_runner.py --assault --maze apartment --shooters 2 --no-evade
```

Training hotkeys: `M` teleports the next mannequin to a random cell,
`T` scatters all mannequins, `P` pauses/resumes patrol, `W` triggers weapon
drop/white flag on the nearest armed mannequin, `R` respawns the swarm and
restarts the assault waves.  The console and overlay show mode
(`HUNT`/`DEFEND`/`ASSESS`/`SWARM_TASK`), threats, `surrendered`,
`flag_recognized`, `hits`; in assault mode also `intercepted`, `breached`,
`waves` and the attackers' `threat_progress` toward the building core.  The
CSV log contains `armed_hits`, `white_flag_found`, `white_flags_recognized`,
`surrendered`, `intercepted`, `breaches`, `sprint_launches`,
`last_hit_speed_mps`, `max_hit_speed_mps`, `pyro_launches`,
`pyro_detonations`, `pyro_hits`, `gun_shots`, `gun_hits`, `evasions`,
`pvo_enemies`, `pvo_intercepts` and `pvo_impacts` columns.

### CQB / special-forces swarm movement (`cqb_tactics.py`)

Both guided (`TrainingScenario.guide_drone`) and autonomous (`SwarmMind`)
training movement now use a tactical planner instead of random point-to-point
wandering.  It works automatically in every training/assault scene and on
`underground_parking`:

* **Full-speed structured sweep** — `TacticalMap` decomposes the reachable area
  into sections, rooms, corridors and lanes.  Drones are paired by sorted
  drone ID (`1+2`, `3+4`, singleton for odd counts); each pair gets a shared
  serpentine/lane sweep queue, so the swarm covers every cell en route to
  contact instead of drifting.
* **Door work and room entry** — the planner finds door edges/groups, forms a
  two-drone stack beside the door, then generates `slicing the pie` arcs
  (slow, weapon/camera locked on the opening) before entry.  Entry tactics are
  selected from room geometry and contacts: `buttonhook` for the #1 point
  drone in a hot/closed room, `corner` for the wing drone covering the
  remaining sector, `diagonal` for small rooms, `cross` for multi-door rooms
  and `limited_penetration` when contact is likely and the room is large.
  Room cells are split by lateral side relative to the entry axis so each
  drone owns a separate sector.
* **Corridor movement** — pairs use formation offsets, `snake`/`ёлочка`
  weaving on long straight runs, cover-to-cover `bound` short holds, and
  `carousel` pressure when holding a chokepoint.
* **Breach / stairwell / bypass** — a `breach` hold (0.55 s) is inserted at
  the stack when a room contains contacts; `stairwell` landings get a short
  hold; `weighted_path` shifts the route to a longer but lower-danger corridor
  (`bypass`) when contacts cover the direct route.
* **Sweep fallback** — with no remaining threats, `next_sweep_order()` drives
  drones through their assigned vehicle/lane sweep cells.

The live training status reports `cqb[bounded=… breaches=… bypasses=…
carousel=… rooms_cleared=… slices=… zones_entered=…]`, and the training cycle
console adds `cqb[rooms=… slice=… breach=… carousel=… bound=… bypass=…]` to each
episode line.  Larger transit sections use a quick pass (`pass`) rather than
room-by-room clearing so parking-lot routes stay compact.

### Training pipeline: learned vision + learned defense policy

Full training loop built on the simulator (numpy only, no external ML stack):

1. `train_vision.py` - generates a synthetic FPV dataset from procedural scenes
   (mannequins armed / unarmed / surrendered), projects the 3D white-flag cloth
   into each rendered frame with the exact camera matrices and visibility
   raycasts, labels the achromatic HSV candidates, trains a small MLP and saves
   `models/white_flag_mlp.npz` + `models/vision_training_history.csv`.  The
   simulator auto-loads the model (`--vision-model`, default
   `models/white_flag_mlp.npz`) and the drone's `detect_white_flag` scores every
   candidate crop with the learned model instead of the HSV heuristic.
2. `train_cnn_vision.py` - trains the ESP32-CAM white-flag CNN on the same
   synthetic candidate crops (16x16 grayscale, per-pixel standardization,
   conv3x3 1->8 + pool, conv3x3 8->16 + pool, dense 256->1). Saves
   `models/white_flag_cnn.npz` + `models/white_flag_cnn_history.csv`; export
   with `tools/export_cnn_to_firmware.py` (see below). Pass
   `--dataset cache.npz` to reuse generated crops between runs.
3. `train_policy.py` - learns the swarm defense autopilot with the
   Cross-Entropy Method on fast headless assault episodes.  The policy is a
   linear feedback controller over 10 onboard features (target vector, velocity,
   5x ToF, yaw error, chase flag, bias) -> forward/right velocity + yaw rate;
   reward = `12*intercepted - 20*breaches - 0.5*wall_touches`.  It starts from
   the heuristic controller and saves `models/defense_policy.npz` +
   `models/policy_training_history.csv`; the simulator auto-loads it
   (`--policy`, default `models/defense_policy.npz`) and uses it in
   `VirtualDrone._training_guidance` (white-flag assessment stays heuristic).

```bash
python train_vision.py --samples 900 --epochs 25
python train_cnn_vision.py --samples 1200 --epochs 40 --dataset /tmp/flag_crops.npz
python train_policy.py --generations 4 --population 10 --episode-seconds 15
```

Both flags accept `off` (e.g. `--policy off`) to disable a learned model and
fall back to the hand-written heuristic.

Headless/CI validation (no PyBullet window, runs for 20 s):

```bash
python sim_runner.py --server --drones 3 --maze labyrinth_1 --headless --duration 20 --standalone
```

Log 1 Hz training/benchmark metrics to CSV (detection time, wall touches,
corridor speed, ping, battery, ToF rays):

```bash
python sim_runner.py --no-opponents --drones 3 --maze labyrinth_1 --headless --duration 60 \
    --csv-log metrics.csv
```

Useful debug flags: `--standalone` (no server), `--target-pos x,y,z`
(place the target for tests), `--espnow-range 8.0`, `--strict-failsafe`
(enables the firmware 2 s full-link-loss emergency landing).

## Controls

PyBullet window hotkeys (the standard PyBullet side panel stays visible;
`--fpv-wall` or hotkey `N` additionally opens the multi-drone FPV wall):

| Key | Action |
|---|---|
| `B` | Toggle simulated server link loss (drops incoming `ControlPacket`s, drones enter `AUTONOMOUS_SWARM` after 200 ms) |
| `T` | Move the target cube (normal mode) / scatter all mannequins (training mode) |
| `R` | Respawn the swarm at the launch room |
| `C` | Cycle the observed unit (drone) in any camera mode |
| `V` | Cycle camera: TOP (transparent ceiling) -> THIRD -> FPV |
| `M` | Training mode: move the next mannequin to a random cell |
| `P` | Training mode: pause/resume mannequin patrol |
| `W` | Training mode: nearest armed mannequin drops weapon and raises a white flag |
| `F` | Training mode: toggle enemy gunfire (`--shooters`) on/off |
| `N` | Toggle the `SWARM FPV WALL` OpenCV window (all drones first-person) |
| `Q` / `ESC` | Quit |

Server HUD hotkeys (see `server/hud_dashboard.py`): `A` arm all,
`D` disarm all, `S` toggle selected, `SPACE` E-stop, `R` force autonomous,
`L` land, `N` cycle selected drone, `1..9` select drone, `Q` quit.

## Network topology

* Video: UDP 5600, fragmented JPEG (`VideoChunkHeader` + 1400-byte chunks).
* Telemetry: UDP 5601, `TelemetryPacket` at 50 Hz + `CamStatusPacket` at 1 Hz.
* Control: server sends to `<source IP>:5602`. All virtual drones share
  `127.0.0.1` on macOS, so `sim_net_bridge.py` binds a router on `0.0.0.0:5602`
  and forwards each datagram by `drone_id` to the per-drone client socket bound
  to a unique local port (`5610 + drone_id - 1`). That socket also transmits
  the drone's video/telemetry, so every drone has an independent UDP client
  and the server needs no changes.

## Modules

| File | Purpose |
|---|---|
| `sim_net_bridge.py` | UDP router on 5602 + per-drone UDP clients, JPEG chunking, packet validation |
| `virtual_drone.py` | Rigid-body 3.5" cinewhoop twin, 5x VL53L1X raycasts, OV2640 FPV, FC/CAM firmware emulation, HSV detector, autonomous navigator |
| `swarm_radio.py` | ESP-NOW beacon/mission exchange, RSSI by distance, IR fallback, mutual data, multi-hop `SwarmRelayPacket` to server |
| `raid_scenario.py` | Guarded-owner raid scenario on real bodies: owner patrol/flee, delayed breach, saboteur shot at the mothership node, electroshock role, permanent neutralisation (`tools/swarm_battle_real.py`) |
| `resilient_tasking.py` | Attack-first DRT layer: `MissionLease` epochs, degradation levels `D0..D4`, FSM with lost-target search/evade overlay, ring sector takeover |
| `maze_builder.py` | Procedural closed mazes, rooms with columns/crates, launch room, movable target |
| `air_defense.py` | ПВО scenario: AA/SAM turret, guided interceptors, waves of enemy kamikaze drones |
| `frame_model.py` | STL-derived 180 mm ducted frame geometry, mass distribution and rigid-body inertia (`3d_models/1..4.stl`) |
| `weather.py` | Deterministic outdoor weather (wind/gusts/rain/fog); calm indoors, applied to drone physics/sensors |
| `mag_detector.py` | Detailed firmware-parity magnetic-inductive detector DSP/tracker, signal model and Perimeter multi-post fusion |
| `mag_training.py` | CEM training of onboard/perimeter detector thresholds against synthetic attack runs (`models/mag_tuned.json`) |
| `solo_pvo.py` | Single-drone PVO vs fibre-optic/short-range drones (ramming only, contact 0.48 m), onboard or joint Perimeter mode |
| `threat_senses.py` | Visual/acoustic/magnetic threat sensors + multi-modal track fusion |
| `evasion_policy.py` | Counter-attack policy runtime (15 features → v_fwd/v_right/v_up/yaw) with trust region |
| `evasion_scenarios.py` | Attack-drone and human melee/projectile counter-attack training scenarios (charge + ram reward) |
| `racing_policy.py` | Racing policy runtime (12 features, weight-aware, 50° tilt / 8 m/s) |
| `racing.py` | Weighted high-speed maze race course and episode runner with weather |
| `train_all_cycle.py` | Continuous all-scenario training cycle with 30-min location rotation and crash-safe checkpoints/history |
| `viewer_wall.py` | OpenCV FPV wall: live first-person tiles of all drones + HUD text, used by `--show` and `sim_runner.py --fpv-wall` |
| `sim_runner.py` | PyBullet loop, scheduling, metrics, hotkeys, debug rays/overlay |
| `policy_runtime.py` | Shared combat linear-policy runtime (10 features → v_fwd/v_right/yaw + tilt); single source of truth for the simulator and the firmware export |
| `../tools/export_to_firmware.py` | Sim-to-real exporter (in `tools/`): trained CEM policies → `firmware/fc/src/trained_policy_data.h`, swarm tuning → `firmware/cam/include/swarm_tuned_params.h`, plus host cross-check (`--verify`) |

## Sim-to-real: export trained policies to the real FC

Training artifacts (from `train_all_cycle.py`) are exported to C++ headers and
run on the flight controller by `firmware/fc/src/trained_policy.cpp`:

```bash
cd tools
python export_to_firmware.py --list        # scenarios / generations / val_reward
python export_to_firmware.py               # writes headers + manifest, verifies
```

- `--verify` compiles `trained_policy.cpp` (and `autonomous_nav.cpp`) for the
  host and checks 240 input sweeps against `policy_runtime.py` (features ≤3e-7,
  outputs ≤3e-5) plus the FNV-1a checksums stored in the generated header.
- `firmware/fc/src/main.cpp` enables the default policy (`assault_autonomous`)
  for `SWARM_STATE_AUTONOMOUS_SWARM`; override with
  `-DFC_TRAINED_POLICY_SCENARIO="hunt_autonomous"` or disable with
  `-DFC_USE_TRAINED_POLICY=0`.
- White-flag CNN: `python3 tools/export_cnn_to_firmware.py` writes
  `firmware/cam/include/edge_cnn_data.h` (weights, normalization, threshold,
  checksum) and host-verifies `edge_cnn.cpp` against numpy. On the CAM the CNN
  is enabled by `MissionTargetPacket.target_type = TARGET_TYPE_CNN_FLAG (4)`
  (server: `SWARM_TARGET_TYPE=cnn_flag`, which defaults the HSV window to the
  achromatic white mask). If the model is missing/disabled the detector falls
  back to the plain HSV path.
- Colour-invariant weapon/threat detector: `train_weapon_cnn.py` trains a 16x16
  grayscale CNN (`models/weapon_cnn.npz`) on synthesized weapon frames, live
  feedback and real photo datasets. The server uses it with
  `SWARM_TARGET_TYPE=weapon` (`TARGET_TYPE_WEAPON_SHAPE = 5`) and the CAM
  mirrors the same scales: a 16x16 whole-frame view decides whether the scene
  is a threat, then 32/64/96-wide sliding windows localize the weapon. Each
  crop is zero-mean/unit-variance normalized, so paint colour/lighting does not
  matter. In the web console use **＋ Есть оружие** / **－ Нет оружия** to save
  the current frame with the active detection bbox into
  `models/weapon_feedback/`; fine-tune with
  `python train_weapon_cnn.py --feedback-dir models/weapon_feedback`. Real
  photo folders can be added with `--dataset-dir <dir>` (flat armed photos or
  `weapon/` + `negative/`) and `--negative-dir <dir>` (repeatable flat folders
  of surrendering/unarmed/civilian people). Use `--dataset-repeat` /
  `--negative-repeat` to balance scarce photo classes; flat photos contribute
  their whole-frame 16x16 view (plus a mirrored view). Use only legally
  licensed images. Synthetic negatives include specular glare/flare, wires
  across the lens and head/shoulder silhouettes so highlights are not mistaken
  for weapons.
- Manifest: `sim/models/export/deploy_manifest.json` (git-ignored).
- Details, feature table and transfer caveats: see [`docs/SIMULATION_AND_TRAINING.md`](../docs/SIMULATION_AND_TRAINING.md) §4.5.
