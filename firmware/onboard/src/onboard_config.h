#pragma once

/* Project B: lightweight onboard gradiometric detector for a drone carrier.
 * Internal ESP32 ADC1 via I2S0 DMA, short FFT, RPM self-noise cancellation.
 */

#define ONBOARD_ADC_GPIO            34
#define ONBOARD_ADC_CHANNEL         ADC1_CHANNEL_6
#define ONBOARD_ADC_ATTEN           ADC_ATTEN_DB_12
#define ONBOARD_I2S_PORT            I2S_NUM_0
#define ONBOARD_SAMPLE_RATE_HZ      16000.0f
#define ONBOARD_I2S_DMA_BUF_COUNT   8
#define ONBOARD_I2S_DMA_BUF_LEN     256
#define ONBOARD_RAW_CHUNK_WORDS     512

#define ONBOARD_FFT_SIZE            512
#define ONBOARD_FFT_HOP             128
#define ONBOARD_RING_SIZE           8192
#define ONBOARD_MAX_BAND_BINS       256

#define ONBOARD_FREQ_MIN_HZ         400.0f
#define ONBOARD_FREQ_MAX_HZ         4000.0f
#define ONBOARD_SNR_THRESHOLD_DB    12.0f
#define ONBOARD_CONFIRM_WINDOWS     2u      /* 32 ms window + 8 ms hop -> ~40 ms */
#define ONBOARD_RELEASE_WINDOWS     4u
#define ONBOARD_TRACK_MIN_TOL_HZ    70.0f
#define ONBOARD_TRACK_TOL_FRAC      0.03f
#define ONBOARD_ALERT_MIN_CONF      35.0f
#define ONBOARD_TREND_EMA_ALPHA     0.35f
#define ONBOARD_TREND_REF_ALPHA     0.08f
#define ONBOARD_TREND_THRESHOLD_DB  1.5f
#define ONBOARD_HARMONIC_MIN_SNR_DB 9.0f

/* Blind spectral self-noise cancellation (works without RPM telemetry). */
#define ONBOARD_SELF_BASELINE_ALPHA 0.02f
#define ONBOARD_SELF_SUBTRACT       0.90f

/* RPM-informed harmonic excision. */
#define ONBOARD_MOTOR_POLE_PAIRS    7u
#define ONBOARD_RPM_MAX_HARMONICS   12u
#define ONBOARD_RPM_TIMEOUT_MS      1000u
#define ONBOARD_RPM_TOL_FRAC        0.02f
#define ONBOARD_RPM_MASK_MIN_BINS   4u     /* covers Blackman-Harris main lobe */

/* Output link to flight controller / main ESP32: UART2 921600 + TARGET_LOCK. */
#define ONBOARD_UART_PORT           UART_NUM_2
#define ONBOARD_UART_TX_PIN         17
#define ONBOARD_UART_RX_PIN         16
#define ONBOARD_UART_BAUD           921600
#define ONBOARD_UART_TX_BUF         4096
#define ONBOARD_UART_RX_BUF         2048
#define ONBOARD_TARGET_LOCK_PIN     26
#define ONBOARD_STATUS_LED_PIN      2

/* FC RPM telemetry arrives on the same 921600 UART2 (RX) as TelemetryRpmPacket.
 * Optional legacy MSP input is not used; adapters can call onboardRpmSetMotorRpm(). */
#define ONBOARD_THROTTLE_MAX_RPM    25000u  /* fallback if FC sends throttle 0..2000 */
#define ONBOARD_ADC_TASK_CORE       0
#define ONBOARD_DSP_TASK_CORE       1
#define ONBOARD_RPM_TASK_CORE       0
#define ONBOARD_ADC_TASK_PRIO       18
#define ONBOARD_DSP_TASK_PRIO       10
#define ONBOARD_RPM_TASK_PRIO       8
#define ONBOARD_ADC_TASK_STACK      4096
#define ONBOARD_DSP_TASK_STACK      8192
#define ONBOARD_RPM_TASK_STACK      3072

#ifndef ONBOARD_DEBUG
#define ONBOARD_DEBUG               1
#endif
