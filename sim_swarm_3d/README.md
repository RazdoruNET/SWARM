# SWARM 3D SITL — PyBullet simulator

A software-in-the-loop simulator for the SWARM micro-UAV project. It speaks
the real binary UDP protocol from [`../shared/protocol.py`](../shared/protocol.py)
and works with the unmodified [`../server_swarm_ai`](../server_swarm_ai) server.

## Install

```bash
cd sim_swarm_3d
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run server + simulator

Terminal 1 (ground station, arm with `A` in the HUD window):

```bash
cd server_swarm_ai
python main.py
```

Terminal 2 (swarm of 3 drones in `labyrinth_1`):

```bash
cd sim_swarm_3d
python sim_runner.py --drones 3 --maze labyrinth_1
```

Standalone demo without the server (drones arm autonomously, QVGA camera):

```bash
python sim_runner.py --drones 3 --maze labyrinth_1 --standalone
```

Headless/CI validation (no PyBullet window, runs for 20 s):

```bash
python sim_runner.py --drones 3 --maze labyrinth_1 --headless --duration 20 --standalone
```

## Controls

PyBullet window hotkeys:

| Key | Action |
|---|---|
| `B` | Toggle simulated server link loss (drops incoming `ControlPacket`s, drones enter `AUTONOMOUS_SWARM` after 200 ms) |
| `T` | Move the target cube to a random room / corridor cell |
| `R` | Respawn the swarm at the launch room |
| `C` | Cycle the observer camera between drones |
| `Q` / `ESC` | Quit |

Server HUD hotkeys (see `server_swarm_ai/hud_dashboard.py`): `A` arm all,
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
| `swarm_radio.py` | ESP-NOW beacon/mission exchange, RSSI by distance, mutual data, multi-hop `SwarmRelayPacket` to server |
| `maze_builder.py` | Procedural closed mazes, rooms with columns/crates, launch room, movable target |
| `sim_runner.py` | PyBullet loop, scheduling, metrics, hotkeys, debug rays/overlay |
