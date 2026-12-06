#pragma once
#include <cstddef>
#include <cstdint>

namespace command_features {
constexpr int kSampleRate = 16000;
constexpr int kAudioSamples = 48000;
constexpr int kFrameLength = 512;
constexpr int kFrameStep = 256;
constexpr int kFrames = 186;
constexpr int kMelBins = 40;
constexpr int kFeatureCount = kFrames * kMelBins;

struct VadResult {
    bool detected;
    int start_sample;
    float threshold;
    float noise_floor;
};

// The high-pass filter is used for VAD only; features use raw PCM.
VadResult detect_speech(const int16_t *pcm);

// Returns true when all features were generated successfully.
// The output is normalized float features in [time, mel] order.
bool extract_features(const int16_t *pcm, float *features, VadResult *vad);
}  // namespace command_features
