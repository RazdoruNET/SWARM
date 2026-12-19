#pragma once

/* Project A: stationary perimeter inductive detector.
 * PCM1808 24-bit stereo I2S ADC (left channel used) + RS-485 + optional 1PPS.
 */

/* PCM1808 I2S wiring (ESP32 is I2S master; PCM1808 is slave). */
#define PERIMETER_I2S_PORT          I2S_NUM_0
#define PERIMETER_PCM_MCLK_PIN      0       /* SCKI, 256*Fs = 4.096 MHz */
#define PERIMETER_PCM_BCK_PIN       26
#define PERIMETER_PCM_LRCK_PIN      25
#define PERIMETER_PCM_DOUT_PIN      35
#define PERIMETER_SAMPLE_RATE_HZ    16000.0f
#define PERIMETER_I2S_DMA_BUF_COUNT 8
#define PERIMETER_I2S_DMA_BUF_LEN   256
#define PERIMETER_RAW_FRAMES        256     /* stereo frames per i2s_read */

/* Long-window spectral processing. */
#define PERIMETER_FFT_SIZE          4096
#define PERIMETER_FFT_HOP           1024
#define PERIMETER_RING_SIZE         4096    /* power of two, 32-bit samples */
#define PERIMETER_AVG_ALPHA         0.25f   /* non-coherent spectrum integration */
#define PERIMETER_FREQ_MIN_HZ       400.0f
#define PERIMETER_FREQ_MAX_HZ       4000.0f
#define PERIMETER_SNR_THRESHOLD_DB  12.0f
#define PERIMETER_CONFIRM_WINDOWS   3u
#define PERIMETER_RELEASE_WINDOWS   6u
#define PERIMETER_TRACK_MIN_TOL_HZ  35.0f
#define PERIMETER_TRACK_TOL_FRAC    0.03f
#define PERIMETER_ALERT_MIN_CONF    35.0f
#define PERIMETER_TREND_EMA_ALPHA   0.25f
#define PERIMETER_TREND_REF_ALPHA   0.05f
#define PERIMETER_TREND_THRESHOLD_DB 1.0f
#define PERIMETER_HARMONIC_MIN_SNR_DB 6.0f
#define PERIMETER_MAX_BAND_BINS     1024

/* RS-485 transceiver on UART2. DE is active high; /RE tied to GND. */
#define PERIMETER_RS485_UART        UART_NUM_2
#define PERIMETER_RS485_TX_PIN      17
#define PERIMETER_RS485_RX_PIN      16
#define PERIMETER_RS485_DE_PIN      4
#define PERIMETER_RS485_BAUD        921600
#define PERIMETER_RS485_TX_BUF      4096
#define PERIMETER_RS485_RX_BUF      1024

#define PERIMETER_ALERT_PIN         27
#define PERIMETER_STATUS_LED_PIN    2
#define PERIMETER_PPS_PIN           33      /* optional GPS 1PPS, 3.3 V */

#ifndef PERIMETER_NODE_ID
#define PERIMETER_NODE_ID           1
#endif

#define PERIMETER_ADC_TASK_CORE     0
#define PERIMETER_DSP_TASK_CORE     1
#define PERIMETER_ADC_TASK_PRIO     18
#define PERIMETER_DSP_TASK_PRIO     10
#define PERIMETER_ADC_TASK_STACK    4096
#define PERIMETER_DSP_TASK_STACK    8192

#ifndef PERIMETER_DEBUG
#define PERIMETER_DEBUG             1
#endif
