#pragma once
#include <cstdint>
#include "audio_features.h"

namespace command_cnn {
struct Prediction {
    bool valid;
    bool vad_detected;
    int raw_class;
    int final_class;
    float scores[5];
    int64_t features_us;
    int64_t inference_us;
};

bool initialize();
Prediction predict(const int16_t *pcm);
const char *label(int index);
}  // namespace command_cnn
