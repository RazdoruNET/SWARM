# Fiber-follower payload

## Purpose

The payload follows an active or visible optical-fiber line and publishes a
protected track to the flight controller.  It does not infer a free-space
fiber route on a camera alone: it combines visual line geometry, an IR
photodiode/APD channel and a tension sensor.

## Hardware

Independent-controller rule:

* FC: separate ESP32-WROOM-DA.
* Camera: separate ESP32-CAM or K230.
* Magnetic detector: separate ESP32-WROOM-DA / ESP32 onboard/perimeter.
* Fiber payload: separate ESP32-CAM/S3/K230 module.

The fiber payload is a fifth independent controller: it is not executed inside
the FC, CAM or the onboard magnetic detector. In a standard four-controller
architecture the payload is an independent ESP32-CAM/S3/K230 module connected
to the FC with UART only during pairing and as a track-advisory transport.

* ESP32-CAM or ESP32-S3-CAM compatible controller
* OV2640 camera or a 850/940 nm NIR-compatible replacement
* 850 nm APD/photodiode input on ADC1
* tension/load cell on ADC1
* 2× 50 Hz pan/tilt servos
* gripper/line clamp servo
* 3.3 V logic isolating LDO
* 5 V servo rail with 470–1000 µF local bulk capacitance
* UART 921600 to the FC onboard UART

The payload is mechanically limited to 52 × 42 × 18 mm.  The guide slot is
mechanically coupled to a tension spring and must never transfer more than
8 N of axial force to the fiber.

## Wiring

| Payload | FC |
|---|---|
| UART TX 14 | FC UART1 RX GPIO5 |
| UART RX 15 | FC UART1 TX GPIO14 |
| GND | FC GND |
| 5 V | regulated 5 V payload rail |
| IR photodiode | ADC34 GPIO |
| tension/load cell | ADC35 GPIO |
| pan servo | GPIO12 |
| tilt servo | GPIO13 |
| clamp servo | GPIO33 |

The payload UART must remain isolated from FC motor-phase PWM and ESC noise.
Use a common ground, 100 nF at the UART transceiver and a 220 Ω series
resistor on each UART line.

## Automatic pairing

1. Payload sends `FIBER_PAIR HELLO` every 500 ms.
2. FC returns `FIBER_PAIR CHALLENGE` with an 8-byte random nonce.
3. Payload calculates `HMAC-SHA256(shared_key, nonce || payload_id || drone_id || firmware_version)` and returns the first 16 bytes.
4. FC verifies the response. If valid, FC sends `PAIRED` and enables shared-vision fusion.
5. Re-pair starts if no valid pair/track frame arrives for 3 seconds.

`CHANGE_ME_FIBER_PAYLOAD_KEY` is rejected at runtime; deploy a unique per-fleet
key to both `FIBER_AUTH_KEY` and `FC_FIBER_AUTH_KEY`.

## Optical limitations

* OV2640 without IR-cut: useful around 850–940 nm.
* 1300/1550 nm bare-fiber systems require an InGaAs photodiode/APD.
* Passive fiber that emits no measurable light will not be detected; use line
  scattering, the clamped edge, or a low-energy 850 nm inspection beam.
* A polarization-maintaining or screened cable can block visual detection.

## Hardware profiles

### Budget / ESP32-S3-CAM

* Controller: ESP32-S3-CAM N16R8 or ESP32-S3 N16R8 dev board.
* Camera: OV9281 mono global shutter, or OV2640 only for low-cost tests.
* IR: 850 nm LED/VCSEL + Si photodiode/TIA.
* Processing: local ESP32 vision, HMAC pairing, 10 Hz track packet.
* Estimated mass: 90 g payload core.
* Estimated BOM: 5,000–12,000 RUB.
* Time scale: 120 FPS at low resolution.

PlatformIO environment: `esp32s3-fiber-budget`.

### High-end / CanMV K230

* Controller: CanMV K230 + ESP32-S3 UART/servo adapter.
* Camera: OV9281 mono global shutter.
* IR: InGaAs photodiode/APD for 1300/1550 nm.
* Processing: K230 line segmentation/NN/localisation; ESP32-S3 handles
  servo safety and pairing.
* Estimated mass: 220 g core before mechanical clamp.
* Estimated BOM: 25,000–60,000 RUB.
* Time scale: 60 FPS at 640×480.

Host implementation: `firmware/payload_fiber/k230/fiber_payload.py`.

## Safety

* No clamp closes unless tension is below 8 N and line confidence is >50%.
* The gripper servo is released on UART loss, power loss or 3-second timeout.
* The payload never arms motors or changes flight state.
* Shared vision is advisory; FC requires line/tension validity and ToF clearance.

## Acoustic status interface

The payload and drone may optionally exchange status by motor/propeller
patterns or a low-power piezo/acoustic channel:

* `ACK`
* `TARGET_FOUND`
* `LINK_LOST`
* `MOTHERSHIP_OFFLINE`
* `LOW_BATTERY`
* `ESTOP`
* `ECHO_PING`

Motor echo/status pulses are capped by a ±40 throttle-unit budget and never
change ControlPacket or PidMixer decision logic. Echo is advisory: only
high-SNR samples update the estimate. A lost echo signal never closes the
mechanical clamp or changes altitude.
