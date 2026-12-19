#pragma once

/* Dedicated inductive magnetic anomaly detector (ESP32-WROOM-32).
 *
 * Analog front-end output -> GPIO34 (ADC1_CH6, input-only, 11 dB atten).
 * I2S0 built-in ADC mode is used for continuous DMA capture; Wi-Fi/BT stay off.
 */

#define MAG_ADC_GPIO               34
#define MAG_ADC_CHANNEL            ADC1_CHANNEL_6
#define MAG_ADC_ATTEN              ADC_ATTEN_DB_12

/* Dedicated UART2 link to the main controller. */
#define MAG_UART_PORT              UART_NUM_2
#define MAG_UART_TX_PIN            17
#define MAG_UART_RX_PIN            16
#define MAG_UART_BAUD              921600
#define MAG_UART_TX_BUF            4096
#define MAG_UART_RX_BUF            1024

#define MAG_ALERT_PIN              26
#define MAG_STATUS_LED_PIN         2

/* I2S built-in ADC + DSP. */
#define MAG_I2S_PORT               I2S_NUM_0
#define MAG_SAMPLE_RATE_HZ         16000.0f
#define MAG_I2S_DMA_BUF_COUNT      8
#define MAG_I2S_DMA_BUF_LEN        256
#define MAG_RAW_CHUNK_WORDS        512

#define MAG_FFT_SIZE               2048
#define MAG_FFT_HOP                512
#define MAG_RING_SIZE              8192

#define MAG_FREQ_MIN_HZ            400.0f
#define MAG_FREQ_MAX_HZ            4000.0f

/* CFAR / tracking thresholds (also adjustable at runtime with THR <dB>). */
#define MAG_SNR_THRESHOLD_DB       12.0f
#define MAG_CONFIRM_WINDOWS        3u
#define MAG_RELEASE_WINDOWS        5u
#define MAG_TRACK_MIN_TOL_HZ       40.0f
#define MAG_TRACK_TOL_FRAC         0.035f
#define MAG_ALERT_MIN_CONFIDENCE   35.0f
#define MAG_TREND_EMA_ALPHA        0.30f
#define MAG_TREND_REF_ALPHA        0.06f
#define MAG_TREND_THRESHOLD_DB     1.0f
#define MAG_HARMONIC_MIN_SNR_DB    6.0f

#define MAG_ADC_TASK_CORE          0
#define MAG_DSP_TASK_CORE          1
#define MAG_ADC_TASK_PRIO          18
#define MAG_DSP_TASK_PRIO          10
#define MAG_ADC_TASK_STACK         4096
#define MAG_DSP_TASK_STACK         8192

#ifndef MAG_DEBUG
#define MAG_DEBUG                  1
#endif
