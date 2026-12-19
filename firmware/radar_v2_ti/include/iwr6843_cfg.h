#pragma once

/* Embedded TI mmWave CLI configuration. Mirrors data/*.cfg.
 * RADAR_V2_CFG_VARIANT selects the profile sent over Config UART at boot:
 *   0 = iwr6843isk_oob_longrange.cfg (point cloud, 125 m, 20 Hz)
 *   1 = iwr6843isk_uav_doppler.cfg   (UAV, 120 m, 50 Hz)
 *   2 = iwr6843isk_vitals_ref.cfg    (TI Vital Signs firmware, short range)
 */

#ifndef RADAR_V2_CFG_VARIANT
#define RADAR_V2_CFG_VARIANT 0
#endif

static const char kIwr6843CfgOobLongRange[] = R"CFG(
% IWR6843ISK OOB demo (mmWave SDK 3.x) - long-range point cloud
% 60 GHz, 3TX/4RX TDM-MIMO, 1024 ADC samples @ 12.5 Msps
% Rmax(80%) = 125 m, range resolution = 0.153 m, frame = 20 Hz
% Velocity resolution = 0.076 m/s, Vmax(TDM-3TX) = +/-3.6 m/s
sensorStop
flushCfg
dfeDataOutputMode 1
channelCfg 15 7 0
adcCfg 2 1
adcbufCfg -1 0 1 1 1
lowPower 0 0
profileCfg 0 60.0 20 6 95 0 0 12 1 1024 12500 0 0 40
chirpCfg 0 0 0 0 0 0 0 1
chirpCfg 1 1 0 0 0 0 0 4
chirpCfg 2 2 0 0 0 0 0 2
frameCfg 0 2 96 0 50 1 0
guiMonitor -1 1 0 0 0 0 1
cfarCfg -1 0 2 8 4 3 0 15.0 0
cfarCfg -1 1 0 4 2 3 1 15.0 0
multiObjBeamForming -1 1 0.5
calibDcRangeSig -1 0 -5 8 256
clutterRemoval -1 0
compRangeBiasAndRxChanPhase 0.0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0
measureRangeBiasAndRxChanPhase 0 1.0 0.2
aoaFovCfg -1 -60 60 -30 30
cfarFovCfg -1 0 0.25 125.0
cfarFovCfg -1 1 -10.0 10.0
extendedMaxVelocity -1 0
CQRxSatMonitor 0 3 4 63 0
CQSigImgMonitor 0 127 4
analogMonitor 0 0
lvdsStreamCfg -1 0 0 0
bpmCfg -1 0 0 0
calibData 0 0 0
sensorStart
)CFG";

static const char kIwr6843CfgUavDoppler[] = R"CFG(
% IWR6843ISK OOB demo - UAV / fast micro-Doppler profile
% 60 GHz, 2TX/4RX TDM-MIMO (TX0 + TX2), 512 ADC samples @ 12.5 Msps
% Rmax(80%) = 120 m, range resolution = 0.293 m, frame = 50 Hz
% Vmax(TDM-2TX) = +/-10.4 m/s, velocity resolution = 0.163 m/s
sensorStop
flushCfg
dfeDataOutputMode 1
channelCfg 15 5 0
adcCfg 2 1
adcbufCfg -1 0 1 1 1
lowPower 0 0
profileCfg 0 60.0 10 6 50 0 0 12.5 1 512 12500 0 0 40
chirpCfg 0 0 0 0 0 0 0 1
chirpCfg 1 1 0 0 0 0 0 4
frameCfg 0 1 128 0 20 1 0
guiMonitor -1 1 0 0 0 0 1
cfarCfg -1 0 2 8 4 3 0 15.0 0
cfarCfg -1 1 0 4 2 3 1 15.0 0
multiObjBeamForming -1 1 0.5
calibDcRangeSig -1 0 -5 8 256
clutterRemoval -1 1
compRangeBiasAndRxChanPhase 0.0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0
measureRangeBiasAndRxChanPhase 0 1.0 0.2
aoaFovCfg -1 -60 60 -30 30
cfarFovCfg -1 0 0.25 125.0
cfarFovCfg -1 1 -10.5 10.5
extendedMaxVelocity -1 0
CQRxSatMonitor 0 3 4 63 0
CQSigImgMonitor 0 127 4
analogMonitor 0 0
lvdsStreamCfg -1 0 0 0
bpmCfg -1 0 0 0
calibData 0 0 0
sensorStart
)CFG";

static const char kIwr6843CfgVitalsRef[] = R"CFG(
% IWR6843ISK Vital Signs demo reference profile (short range, 0.4-2 m)
% Use with TI mmWave Radar Toolbox "Vital Signs" firmware.
% NOTE: exact CLI commands (vitalSignsCfg / motionDetection) depend on the
% flashed demo version; verify against the matching TI Radar Toolbox release.
sensorStop
flushCfg
dfeDataOutputMode 1
channelCfg 15 5 0
adcCfg 2 1
adcbufCfg -1 0 0 1 1
profileCfg 0 60 250 10 40 0 0 98 1 64 2200 0 0 40
chirpCfg 0 0 0 0 0 0 0 1
chirpCfg 1 1 0 0 0 0 0 4
frameCfg 0 1 168 0 250 1 0
lowPower 0 0
guiMonitor 1 16 1
dvsGuiMonitor 0 0 0 0 0
vitalSignsCfg 0.3 0.9 256 512 4 0.1 0.05 100000 300000
motionDetection 0 20 2.0 0
sensorStart
)CFG";

static inline const char *iwr6843SelectedCfg(void) {
#if RADAR_V2_CFG_VARIANT == 1
    return kIwr6843CfgUavDoppler;
#elif RADAR_V2_CFG_VARIANT == 2
    return kIwr6843CfgVitalsRef;
#else
    return kIwr6843CfgOobLongRange;
#endif
}
