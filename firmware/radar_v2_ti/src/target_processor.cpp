#include "target_processor.h"

#include <math.h>
#include <string.h>

#include "protocol.h"
#include "radar_v2_config.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kRadToDeg = 180.0f / kPi;

inline float clampf(float v, float lo, float hi) {
    if (!isfinite(v)) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline float angleDiff(float a, float b) {
    float d = a - b;
    while (d > 180.0f) d -= 360.0f;
    while (d < -180.0f) d += 360.0f;
    return fabsf(d);
}

} // namespace

/* -------------------------------------------------------------------------- */
/*  VitalTracker                                                              */
/* -------------------------------------------------------------------------- */

void VitalTracker::reset() {
    summary_ = VitalSummary{};
    ema_breath_ = 0.0f;
    ema_heart_ = 0.0f;
}

void VitalTracker::update(const RadarFrame &frame, uint32_t now_ms) {
    bool got = false;
    float b = 0.0f, h = 0.0f, conf = 0.0f, phase = 0.0f;
    bool motion = false;

    if (frame.has_vitals) {
        for (uint16_t i = 0; i < frame.vital_count; ++i) {
            const RadarVital &v = frame.vitals[i];
            if (!v.valid) continue;
            const bool b_ok = v.breath_bpm >= RADAR_V2_BREATH_MIN_BPM &&
                              v.breath_bpm <= RADAR_V2_BREATH_MAX_BPM;
            const bool h_ok = v.heart_bpm >= RADAR_V2_HEART_MIN_BPM &&
                              v.heart_bpm <= RADAR_V2_HEART_MAX_BPM;
            if (!b_ok && !h_ok) continue;
            b = b_ok ? v.breath_bpm : 0.0f;
            h = h_ok ? v.heart_bpm : 0.0f;
            conf = clampf(v.confidence, 0.0f, 1.0f);
            phase = v.phase_mm;
            motion = v.motion;
            got = true;
            if (b_ok && h_ok) break; /* prefer a complete vital record */
        }
    }

    if (got && !motion) {
        if (b > 0.0f) {
            ema_breath_ = (ema_breath_ <= 0.0f) ? b : (ema_breath_ + 0.25f * (b - ema_breath_));
        }
        if (h > 0.0f) {
            ema_heart_ = (ema_heart_ <= 0.0f) ? h : (ema_heart_ + 0.25f * (h - ema_heart_));
        }
        summary_.breath_bpm = ema_breath_;
        summary_.heart_bpm = ema_heart_;
        summary_.phase_mm = phase;
        uint8_t c = (uint8_t)lroundf(conf * 100.0f);
        if (b > 0.0f) c = (uint8_t)(c > 70 ? c : 70);
        summary_.confidence = c;
        summary_.last_ms = now_ms;
    }

    const bool fresh = summary_.last_ms != 0u &&
                       ((uint32_t)(now_ms - summary_.last_ms) <= RADAR_V2_VITAL_HOLD_MS);
    summary_.valid = fresh && (ema_breath_ > 0.0f || ema_heart_ > 0.0f) &&
                     summary_.confidence >= RADAR_V2_VITAL_MIN_CONF;
}

/* -------------------------------------------------------------------------- */
/*  TargetProcessor                                                           */
/* -------------------------------------------------------------------------- */

void TargetProcessor::begin() { reset(); }

void TargetProcessor::reset() {
    out_count_ = 0;
    memset(stored_, 0, sizeof(stored_));
    memset(out_, 0, sizeof(out_));
    next_id_ = 1;
}

TargetProcessor::Stored &TargetProcessor::allocateStored() {
    /* Reuse the oldest slot when all are busy. */
    size_t oldest = 0;
    uint32_t oldest_ms = UINT32_MAX;
    for (size_t i = 0; i < kMaxStored; ++i) {
        if (!stored_[i].used) return stored_[i];
        if (stored_[i].last_ms < oldest_ms) {
            oldest_ms = stored_[i].last_ms;
            oldest = i;
        }
    }
    memset(&stored_[oldest], 0, sizeof(Stored));
    return stored_[oldest];
}

void TargetProcessor::classify(Stored &s, const VitalSummary &vital, uint32_t now_ms) {
    s.flags = SWARM_RADAR_TRACK_FLAG_VALID;
    s.class_id = SWARM_RADAR_CLASS_UNKNOWN;

    const bool fast = fabsf(s.velocity_mps) >= RADAR_V2_UAV_SPEED_MPS;
    const bool micro = s.spread_mps >= RADAR_V2_UAV_SPREAD_MPS && s.range_m >= 3.0f;

    if (fast || micro) {
        s.class_id = SWARM_RADAR_CLASS_UAV;
        s.flags |= SWARM_RADAR_TRACK_FLAG_UAV | SWARM_RADAR_TRACK_FLAG_MICRO_DOPPLER;
        if (s.confidence < 70) s.confidence = 70;
    } else if (vital.valid && s.range_m <= 45.0f && fabsf(s.velocity_mps) <= 2.5f) {
        s.class_id = SWARM_RADAR_CLASS_HUMAN;
        s.flags |= SWARM_RADAR_TRACK_FLAG_HUMAN | SWARM_RADAR_TRACK_FLAG_VITAL;
        if (vital.confidence > s.confidence) s.confidence = vital.confidence;
    }
    if (s.class_id == SWARM_RADAR_CLASS_UAV) {
        s.flags |= SWARM_RADAR_TRACK_FLAG_ALERT;
    }
    (void)now_ms;
}

void TargetProcessor::emit(const Stored &s) {
    if (out_count_ >= kMaxOut) return;
    ProcessedTarget &t = out_[out_count_++];
    t.id = s.id;
    t.class_id = s.class_id;
    t.flags = s.flags;
    t.confidence = s.confidence;
    t.x = s.x;
    t.y = s.y;
    t.z = s.z;
    t.range_m = s.range_m;
    t.azimuth_deg = s.azimuth_deg;
    t.elevation_deg = s.elevation_deg;
    t.velocity_mps = s.velocity_mps;
    t.snr_db = s.snr_db;
    t.doppler_spread_mps = s.spread_mps;
    t.point_count = s.point_count;
}

void TargetProcessor::update(const RadarFrame &frame, uint32_t now_ms,
                             const VitalSummary &vital) {
    out_count_ = 0;

    /* Expire stale stored tracks. */
    for (size_t i = 0; i < kMaxStored; ++i) {
        if (stored_[i].used &&
            (uint32_t)(now_ms - stored_[i].last_ms) > RADAR_V2_TRACK_HOLD_MS) {
            stored_[i].used = false;
        }
    }

    if (frame.has_tracks && frame.track_count > 0) {
        processTracks(frame, now_ms, vital);
    } else if (frame.has_points) {
        processPoints(frame, now_ms, vital);
    }
}

void TargetProcessor::processTracks(const RadarFrame &frame, uint32_t now_ms,
                                    const VitalSummary &vital) {
    for (uint16_t i = 0; i < frame.track_count && out_count_ < kMaxOut; ++i) {
        const RadarTrack &tr = frame.tracks[i];
        const float r = sqrtf(tr.x * tr.x + tr.y * tr.y + tr.z * tr.z);
        if (r <= 0.05f || r > RADAR_V2_MAX_RANGE_M) continue;

        /* Find or create stored track with the same id. */
        Stored *s = nullptr;
        for (size_t k = 0; k < kMaxStored; ++k) {
            if (stored_[k].used && stored_[k].id == (uint16_t)tr.id) {
                s = &stored_[k];
                break;
            }
        }
        if (s == nullptr) {
            s = &allocateStored();
            s->used = true;
            s->id = (uint16_t)tr.id;
            s->last_ms = 0;
        }

        s->x = tr.x;
        s->y = tr.y;
        s->z = tr.z;
        s->range_m = r;
        s->azimuth_deg = atan2f(tr.x, tr.y) * kRadToDeg;
        s->elevation_deg = atan2f(tr.z, sqrtf(tr.x * tr.x + tr.y * tr.y)) * kRadToDeg;
        s->vx = tr.vx;
        s->vy = tr.vy;
        s->vz = tr.vz;
        const float radial = (r > 1e-4f) ? (tr.x * tr.vx + tr.y * tr.vy + tr.z * tr.vz) / r : 0.0f;
        s->velocity_mps = radial;
        s->snr_db = 0.0f;
        s->spread_mps = sqrtf(tr.vx * tr.vx + tr.vy * tr.vy + tr.vz * tr.vz);
        s->confidence = (uint8_t)lroundf(clampf(tr.confidence, 0.0f, 1.0f) * 100.0f);
        if (s->confidence < 40) s->confidence = 40;
        s->point_count = 1;
        s->last_ms = now_ms;
        classify(*s, vital, now_ms);
        emit(*s);
    }
}

void TargetProcessor::processPoints(const RadarFrame &frame, uint32_t now_ms,
                                    const VitalSummary &vital) {
    Cluster clusters[kMaxClusters];
    size_t n_clusters = 0;

    for (uint16_t i = 0; i < frame.point_count; ++i) {
        const RadarPoint &pt = frame.points[i];
        if (pt.range_m <= 0.05f || pt.range_m > RADAR_V2_MAX_RANGE_M) continue;
        const bool snr_known = pt.snr_db > -50.0f;
        if (snr_known && pt.snr_db < RADAR_V2_MIN_SNR_DB) continue;

        size_t best = SIZE_MAX;
        float best_score = 1e9f;
        for (size_t c = 0; c < n_clusters; ++c) {
            Cluster &cl = clusters[c];
            const float crange = cl.sum_range / (float)cl.n;
            const float caz = cl.sum_az / (float)cl.n;
            const float cel = cl.sum_el / (float)cl.n;
            const float cdop = cl.sdop / (float)cl.n;
            const float rtol = fmaxf(RADAR_V2_CLUSTER_RANGE_TOL_M,
                                     RADAR_V2_CLUSTER_RANGE_TOL_FRAC * crange);
            if (fabsf(pt.range_m - crange) > rtol) continue;
            if (angleDiff(pt.azimuth_deg, caz) > RADAR_V2_CLUSTER_ANGLE_TOL_DEG) continue;
            if (angleDiff(pt.elevation_deg, cel) > RADAR_V2_CLUSTER_ANGLE_TOL_DEG) continue;
            if (fabsf(pt.doppler - cdop) > RADAR_V2_CLUSTER_DOPPLER_TOL_MPS) continue;
            const float score = fabsf(pt.range_m - crange) + fabsf(pt.doppler - cdop);
            if (score < best_score) {
                best_score = score;
                best = c;
            }
        }

        if (best == SIZE_MAX) {
            if (n_clusters >= kMaxClusters) continue;
            best = n_clusters++;
            Cluster &cl = clusters[best];
            cl = Cluster{};
            cl.min_dop = pt.doppler;
            cl.max_dop = pt.doppler;
        }
        Cluster &cl = clusters[best];
        cl.n++;
        cl.sx += pt.x;
        cl.sy += pt.y;
        cl.sz += pt.z;
        cl.sdop += pt.doppler;
        if (pt.doppler < cl.min_dop) cl.min_dop = pt.doppler;
        if (pt.doppler > cl.max_dop) cl.max_dop = pt.doppler;
        cl.sum_range += pt.range_m;
        cl.sum_az += pt.azimuth_deg;
        cl.sum_el += pt.elevation_deg;
        if (snr_known) {
            cl.sum_snr += pt.snr_db;
            cl.snr_n++;
            if (pt.snr_db > cl.max_snr) cl.max_snr = pt.snr_db;
        }
    }

    for (size_t c = 0; c < n_clusters && out_count_ < kMaxOut; ++c) {
        const Cluster &cl = clusters[c];
        if (cl.n == 0) continue;
        const float inv = 1.0f / (float)cl.n;
        const float x = cl.sx * inv;
        const float y = cl.sy * inv;
        const float z = cl.sz * inv;
        const float range = sqrtf(x * x + y * y + z * z);
        const float az = atan2f(x, y) * kRadToDeg;
        const float el = atan2f(z, sqrtf(x * x + y * y)) * kRadToDeg;
        const float vel = cl.sdop * inv;
        const float spread = cl.max_dop - cl.min_dop;
        const float snr = cl.snr_n > 0 ? cl.sum_snr / (float)cl.snr_n : 0.0f;

        /* Associate with an existing stored track by position + velocity. */
        Stored *s = nullptr;
        float best = 1e9f;
        for (size_t k = 0; k < kMaxStored; ++k) {
            Stored &st = stored_[k];
            if (!st.used) continue;
            const float dpos = sqrtf((st.x - x) * (st.x - x) + (st.y - y) * (st.y - y) +
                                     (st.z - z) * (st.z - z));
            const float dvel = fabsf(st.velocity_mps - vel);
            if (dpos <= RADAR_V2_TRACK_MATCH_DIST_M && dvel <= RADAR_V2_TRACK_MATCH_VEL_MPS) {
                const float score = dpos + 0.5f * dvel;
                if (score < best) {
                    best = score;
                    s = &st;
                }
            }
        }
        if (s == nullptr) {
            s = &allocateStored();
            s->used = true;
            s->id = next_id_++;
            if (next_id_ == 0) next_id_ = 1;
            s->x = x;
            s->y = y;
            s->z = z;
        } else {
            const float alpha = 0.5f;
            s->x += alpha * (x - s->x);
            s->y += alpha * (y - s->y);
            s->z += alpha * (z - s->z);
        }
        s->range_m = sqrtf(s->x * s->x + s->y * s->y + s->z * s->z);
        s->azimuth_deg = atan2f(s->x, s->y) * kRadToDeg;
        s->elevation_deg = atan2f(s->z, sqrtf(s->x * s->x + s->y * s->y)) * kRadToDeg;
        s->velocity_mps = vel;
        s->snr_db = snr;
        s->spread_mps = spread;
        s->point_count = cl.n;
        s->last_ms = now_ms;
        s->confidence = (uint8_t)lroundf(clampf(35.0f + 8.0f * (float)cl.n + 1.5f * snr, 20.0f, 95.0f));
        s->flags = 0;
        s->class_id = SWARM_RADAR_CLASS_UNKNOWN;
        classify(*s, vital, now_ms);
        emit(*s);
    }
}
