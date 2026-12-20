#include "trained_policy.h"

#include <math.h>
#include <string.h>

namespace {
inline float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}
} // namespace

TrainedPolicyInputs trainedPolicyInputsFromBodyTarget(bool valid,
                                                      float fwd_m,
                                                      float right_m) {
    TrainedPolicyInputs in{};
    if (!valid) {
        return in;
    }
    in.t_fwd_m = fwd_m;
    in.t_right_m = right_m;
    in.yaw_err_deg = atan2f(right_m, fwd_m) * 57.2957795f;
    in.chase = true;
    return in;
}

void trainedPolicyFeatures(const TrainedPolicyInputs &in,
                           const uint16_t dist_mm[SWARM_TOF_COUNT],
                           float out[TRAINED_POLICY_FEATURE_COUNT]) {
    const uint16_t front = dist_mm[SWARM_TOF_FRONT];
    const uint16_t left = dist_mm[SWARM_TOF_LEFT];
    const uint16_t right = dist_mm[SWARM_TOF_RIGHT];
    const uint16_t down = dist_mm[SWARM_TOF_DOWN];

    float front_block = 0.0f;
    if (front != SWARM_TOF_NONE) {
        front_block = clampf((TRAINED_POLICY_FRONT_BLOCK_MM - (float)front) /
                                 TRAINED_POLICY_FRONT_BLOCK_MM,
                             0.0f, 1.0f);
    }
    const float lv = (left == SWARM_TOF_NONE)
                         ? TRAINED_POLICY_SIDE_DEFAULT_M
                         : fminf((float)left / 1000.0f,
                                 TRAINED_POLICY_SIDE_DEFAULT_M);
    const float rv = (right == SWARM_TOF_NONE)
                         ? TRAINED_POLICY_SIDE_DEFAULT_M
                         : fminf((float)right / 1000.0f,
                                 TRAINED_POLICY_SIDE_DEFAULT_M);
    const float side_bias = clampf((lv - rv) / 2.0f, -1.0f, 1.0f);
    const float alt_err =
        (down == SWARM_TOF_NONE)
            ? 0.0f
            : clampf((TRAINED_POLICY_ALT_HOLD_MM - (float)down) /
                         TRAINED_POLICY_ALT_HOLD_MM,
                     -1.0f, 1.0f);

    out[0] = clampf(in.t_fwd_m / TRAINED_POLICY_TARGET_SCALE, -2.0f, 2.0f);
    out[1] = clampf(in.t_right_m / TRAINED_POLICY_TARGET_SCALE, -2.0f, 2.0f);
    out[2] = clampf(in.v_fwd_mps / TRAINED_POLICY_VEL_SCALE, -2.0f, 2.0f);
    out[3] = clampf(in.v_right_mps / TRAINED_POLICY_VEL_SCALE, -2.0f, 2.0f);
    out[4] = front_block;
    out[5] = side_bias;
    out[6] = clampf(in.yaw_err_deg / TRAINED_POLICY_YAW_SCALE_DEG, -2.0f, 2.0f);
    out[7] = alt_err;
    out[8] = in.chase ? 1.0f : 0.0f;
    out[9] = 1.0f;
}

int TrainedPolicy::count() { return TRAINED_POLICY_COUNT; }

const char *TrainedPolicy::entryName(int index) {
    if (index < 0 || index >= TRAINED_POLICY_COUNT) return nullptr;
    return kTrainedPolicies[index].name;
}

uint32_t TrainedPolicy::checksum(const float w[TRAINED_POLICY_OUTPUT_COUNT]
                                          [TRAINED_POLICY_FEATURE_COUNT]) {
    const uint8_t *bytes = reinterpret_cast<const uint8_t *>(w);
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < sizeof(float) * TRAINED_POLICY_OUTPUT_COUNT *
                               TRAINED_POLICY_FEATURE_COUNT;
         ++i) {
        hash ^= (uint32_t)bytes[i];
        hash *= 16777619u;
    }
    return hash;
}

int TrainedPolicy::defaultIndex() {
    if (TRAINED_POLICY_DEFAULT_INDEX >= 0 &&
        TRAINED_POLICY_DEFAULT_INDEX < TRAINED_POLICY_COUNT) {
        return TRAINED_POLICY_DEFAULT_INDEX;
    }
    return -1;
}

uint32_t TrainedPolicy::entryChecksum(int index) {
    if (index < 0 || index >= TRAINED_POLICY_COUNT) return 0u;
    return kTrainedPolicies[index].checksum;
}

bool TrainedPolicy::select(int index) {
    if (index < 0 || index >= TRAINED_POLICY_COUNT) return false;
    index_ = index;
    return true;
}

bool TrainedPolicy::selectByName(const char *name) {
    if (name == nullptr) return false;
    for (int i = 0; i < TRAINED_POLICY_COUNT; ++i) {
        if (strcmp(kTrainedPolicies[i].name, name) == 0) {
            index_ = i;
            return true;
        }
    }
    return false;
}

const TrainedPolicyEntry *TrainedPolicy::entry() const {
    if (index_ < 0 || index_ >= TRAINED_POLICY_COUNT) return nullptr;
    return &kTrainedPolicies[index_];
}

const char *TrainedPolicy::name() const {
    const TrainedPolicyEntry *e = entry();
    return e != nullptr ? e->name : "";
}

TrainedPolicyOut TrainedPolicy::apply(
    const float features[TRAINED_POLICY_FEATURE_COUNT]) const {
    TrainedPolicyOut out{};
    const TrainedPolicyEntry *e = entry();
    if (e == nullptr) return out;

    float raw[TRAINED_POLICY_OUTPUT_COUNT];
    for (int o = 0; o < TRAINED_POLICY_OUTPUT_COUNT; ++o) {
        float sum = 0.0f;
        for (int i = 0; i < TRAINED_POLICY_FEATURE_COUNT; ++i) {
            sum += e->w[o][i] * features[i];
        }
        raw[o] = sum;
    }
    out.v_fwd = clampf(raw[0], -TRAINED_POLICY_V_MAX, TRAINED_POLICY_V_MAX);
    out.v_right = clampf(raw[1], -TRAINED_POLICY_V_MAX, TRAINED_POLICY_V_MAX);
    out.yaw_rate_dps = clampf(raw[2], -TRAINED_POLICY_YAW_MAX,
                              TRAINED_POLICY_YAW_MAX);
    out.pitch_deg = clampf(-out.v_fwd * TRAINED_POLICY_TILT_GAIN,
                           -TRAINED_POLICY_TILT_MAX, TRAINED_POLICY_TILT_MAX);
    out.roll_deg = clampf(out.v_right * TRAINED_POLICY_TILT_GAIN,
                          -TRAINED_POLICY_TILT_MAX, TRAINED_POLICY_TILT_MAX);
    return out;
}
