#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <mbedtls/md.h>

#include "cam_config.h"
#include "protocol.h"

/* HMAC-SHA256 authentication shared by CAM UDP control handling and all
 * ESP-NOW frames. The tag is truncated to SWARM_AUTH_TAG_LEN bytes. */

static inline bool swarm_auth_tag(const uint8_t *data, size_t len,
                                  uint8_t *out_tag) {
    const mbedtls_md_info_t *md = mbedtls_md_info_from_type(MBEDTLS_MD_SHA256);
    if (md == nullptr || out_tag == nullptr) {
        return false;
    }
    uint8_t mac[32];
    if (mbedtls_md_hmac(md, (const uint8_t *)CAM_AUTH_KEY,
                        strlen(CAM_AUTH_KEY), data, len, mac) != 0) {
        return false;
    }
    memcpy(out_tag, mac, SWARM_AUTH_TAG_LEN);
    return true;
}

static inline bool swarm_auth_verify(const uint8_t *data, size_t len,
                                     const uint8_t *tag) {
    if (tag == nullptr) {
        return false;
    }
    uint8_t expected[SWARM_AUTH_TAG_LEN];
    if (!swarm_auth_tag(data, len, expected)) {
        return false;
    }
    uint8_t diff = 0;
    for (size_t i = 0; i < SWARM_AUTH_TAG_LEN; ++i) {
        diff |= (uint8_t)(expected[i] ^ tag[i]);
    }
    return diff == 0;
}
