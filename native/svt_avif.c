/* Encode one 8-bit full-range 4:2:0 image with SVT-AV1-HDR. Returns 0 on success. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "EbSvtAv1Enc.h"

void svt_avif_free(uint8_t *data) { free(data); }

static int set(EbSvtAv1EncConfiguration *c, const char *name, int value) {
    char text[16];
    snprintf(text, sizeof text, "%d", value);
    return svt_av1_enc_parse_parameter(c, name, text) != EB_ErrorNone;
}

int svt_avif_encode(const uint8_t *y, const uint8_t *cb, const uint8_t *cr, uint32_t width, uint32_t height,
                    int crf, int preset, uint8_t **out, size_t *size) {
    EbComponentType         *encoder = NULL;
    EbSvtAv1EncConfiguration config;
    int                      result = 1, ready = 0;
    *out  = NULL;
    *size = 0;
    if (svt_av1_enc_init_handle(&encoder, &config) != EB_ErrorNone)
        return 1;
    config.source_width = config.forced_max_frame_width = width;
    config.source_height = config.forced_max_frame_height = height;
    config.encoder_bit_depth                              = 8;
    config.frame_rate_numerator                           = 25;
    config.frame_rate_denominator                         = 1;
    if (set(&config, "avif", 1) || set(&config, "tune", 3) || set(&config, "crf", crf) ||
        set(&config, "preset", preset) || set(&config, "lp", 1) || set(&config, "color-range", 1) ||
        set(&config, "color-primaries", 1) || set(&config, "transfer-characteristics", 13) ||
        set(&config, "matrix-coefficients", 6))
        goto done;
    if (svt_av1_enc_set_parameter(encoder, &config) != EB_ErrorNone || svt_av1_enc_init(encoder) != EB_ErrorNone)
        goto done;
    ready = 1;
    EbSvtIOFormat planes = {0};
    planes.luma = (uint8_t *)y, planes.cb = (uint8_t *)cb, planes.cr = (uint8_t *)cr;
    planes.y_stride = width, planes.cb_stride = planes.cr_stride = width / 2;
    EbBufferHeaderType input = {0}, end = {0};
    input.size = end.size = sizeof input;
    input.p_buffer        = (uint8_t *)&planes;
    input.n_filled_len    = width * height * 3 / 2;
    input.pic_type        = EB_AV1_KEY_PICTURE;
    end.flags             = EB_BUFFERFLAG_EOS;
    end.pic_type          = EB_AV1_INVALID_PICTURE;
    if (svt_av1_enc_send_picture(encoder, &input) != EB_ErrorNone ||
        svt_av1_enc_send_picture(encoder, &end) != EB_ErrorNone)
        goto done;
    for (;;) {
        EbBufferHeaderType *packet = NULL;
        EbErrorType         status = svt_av1_enc_get_packet(encoder, &packet, 1);
        if (status == EB_NoErrorEmptyQueue)
            continue;
        if (status != EB_ErrorNone || !packet)
            break;
        int      last = packet->flags & EB_BUFFERFLAG_EOS;
        uint8_t *grown = packet->n_filled_len ? realloc(*out, *size + packet->n_filled_len) : *out;
        if (packet->n_filled_len && grown) {
            memcpy(grown + *size, packet->p_buffer, packet->n_filled_len);
            *out = grown;
            *size += packet->n_filled_len;
        }
        svt_av1_enc_release_out_buffer(&packet);
        if (last) {
            result = *size == 0;
            break;
        }
    }
done:
    if (ready)
        svt_av1_enc_deinit(encoder);
    svt_av1_enc_deinit_handle(encoder);
    if (result) {
        free(*out);
        *out = NULL;
    }
    return result;
}
