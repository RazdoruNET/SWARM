#pragma once

#include <stdint.h>

#include "protocol.h"
#include "trained_policy_data.h"

/* Runtime for the linear policies trained in sim/ (CEM).
 *
 * Mirrors sim/policy_runtime.py one-to-one:
 *   features = trainedPolicyFeatures(inputs, tof)   (10 normalised values)
 *   out      = policy.apply(features)               (v_fwd, v_right, yaw, tilt)
 *
 * The weights live in trained_policy_data.h and are produced by
 * `python3 tools/export_to_firmware.py`. */

struct TrainedPolicyInputs {
    float t_fwd_m = 0.0f;     /* target/waypoint vector, body axes (m) */
    float t_right_m = 0.0f;
    float v_fwd_mps = 0.0f;   /* body velocity estimate (m/s); 0 if unknown */
    float v_right_mps = 0.0f;
    float yaw_err_deg = 0.0f; /* heading error to the target (+ = turn CW) */
    bool chase = false;       /* true while actively pursuing a target */
};

struct TrainedPolicyOut {
    float v_fwd = 0.0f;       /* clamped to +-TRAINED_POLICY_V_MAX */
    float v_right = 0.0f;
    float yaw_rate_dps = 0.0f;
    float pitch_deg = 0.0f;   /* attitude setpoints from the same mapping
                                 the virtual drone uses */
    float roll_deg = 0.0f;
};

/* Output clamps — must match sim/policy_runtime.py. */
#define TRAINED_POLICY_V_MAX       1.8f
#define TRAINED_POLICY_YAW_MAX     70.0f
#define TRAINED_POLICY_TILT_GAIN   9.0f
#define TRAINED_POLICY_TILT_MAX    14.0f

/* Feature normalisation constants — must match policy_runtime.py. */
#define TRAINED_POLICY_TARGET_SCALE   4.0f
#define TRAINED_POLICY_VEL_SCALE      1.5f
#define TRAINED_POLICY_FRONT_BLOCK_MM 1200.0f
#define TRAINED_POLICY_SIDE_DEFAULT_M 4.0f
#define TRAINED_POLICY_ALT_HOLD_MM    500.0f
#define TRAINED_POLICY_YAW_SCALE_DEG  60.0f

/* Build policy inputs from a target vector in body axes (forward/right, m).
 * Same convention as VirtualDrone._policy_features() in the simulator:
 * yaw_err is + when the target is to the right (clockwise). */
TrainedPolicyInputs trainedPolicyInputsFromBodyTarget(bool valid,
                                                      float fwd_m,
                                                      float right_m);

void trainedPolicyFeatures(const TrainedPolicyInputs &in,
                           const uint16_t dist_mm[SWARM_TOF_COUNT],
                           float out[TRAINED_POLICY_FEATURE_COUNT]);

class TrainedPolicy {
public:
    bool select(int index);
    bool selectByName(const char *name);
    void clear() { index_ = -1; }

    bool hasSelection() const { return index_ >= 0; }
    int index() const { return index_; }
    const TrainedPolicyEntry *entry() const;
    const char *name() const;

    TrainedPolicyOut apply(const float features[TRAINED_POLICY_FEATURE_COUNT]) const;

    static int count();
    static const char *entryName(int index);
    static uint32_t entryChecksum(int index);
    static uint32_t checksum(const float w[TRAINED_POLICY_OUTPUT_COUNT]
                                      [TRAINED_POLICY_FEATURE_COUNT]);
    static int defaultIndex();

private:
    int index_ = -1;
};
