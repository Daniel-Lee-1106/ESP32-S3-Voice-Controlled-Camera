#include "audio_features.h"
#include "mel_weights.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace command_features {
namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr int kFftLength = 512;
constexpr int kSpectrumBins = 257;
constexpr float kMean = -5.038841914000287f;
constexpr float kStd = 4.590846940592037f;
constexpr float kLogFloor = 1.0e-6f;
constexpr int kVadFrameSamples = 320;
constexpr int kVadFrames = 150;
constexpr int kVadMinActiveFrames = 3;
constexpr int kPreRollSamples = 2400;
constexpr int kTargetStartSamples = 3200;

// SciPy: butter(4, 150, btype="highpass", fs=16000, output="sos")
constexpr float kSos[2][6] = {
    {0.92591211974855647f, -1.8518242394971129f, 0.92591211974855647f,
     1.0f, -1.89354234133656f, 0.89683218776432139f},
    {1.0f, -2.0f, 1.0f, 1.0f, -1.9525426196393316f, 0.95593497333644428f},
};

float g_hann[kFftLength];
float g_cos[kFftLength / 2];
float g_sin[kFftLength / 2];

// Sparse Mel Filter ranges
int g_mel_start[kMelBins];
int g_mel_end[kMelBins];

bool g_initialized = false;

void initialize_tables() {
    if (g_initialized) return;

    for (int i = 0; i < kFftLength; ++i) {
        g_hann[i] = 0.5f - 0.5f *
            std::cos(2.0f * kPi * i / kFftLength);
    }

    for (int i = 0; i < kFftLength / 2; ++i) {
        g_cos[i] =
            std::cos(2.0f * kPi * i / kFftLength);

        g_sin[i] =
            -std::sin(2.0f * kPi * i / kFftLength);
    }

    // Find the non-zero range of each Mel filter
    for (int m = 0; m < kMelBins; ++m) {

        int start = kSpectrumBins;
        int end = 0;

        for (int k = 1; k < kSpectrumBins; ++k) {

            if (kMelWeights[m][k] != 0.0f) {

                if (start == kSpectrumBins) {
                    start = k;
                }

                end = k + 1;
            }
        }

        g_mel_start[m] = start;
        g_mel_end[m] = end;
    }

    g_initialized = true;
}
void fft512(float *real, float *imag) {
    for (int i = 1, j = 0; i < kFftLength; ++i) {
        int bit = kFftLength >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(real[i], real[j]);
            std::swap(imag[i], imag[j]);
        }
    }
    for (int len = 2; len <= kFftLength; len <<= 1) {
        const int half = len >> 1;
        const int step = kFftLength / len;
        for (int base = 0; base < kFftLength; base += len) {
            for (int j = 0; j < half; ++j) {
                const int twiddle = j * step;
                const float c = g_cos[twiddle];
                const float s = g_sin[twiddle];
                const int a = base + j;
                const int b = a + half;
                const float tr = c * real[b] - s * imag[b];
                const float ti = s * real[b] + c * imag[b];
                real[b] = real[a] - tr;
                imag[b] = imag[a] - ti;
                real[a] += tr;
                imag[a] += ti;
            }
        }
    }
}

float percentile20(const float *values) {
    float sorted[kVadFrames];
    std::memcpy(sorted, values, sizeof(sorted));
    std::sort(sorted, sorted + kVadFrames);
    // NumPy percentile(..., 20) with linear interpolation: 0.2 * (150 - 1).
    constexpr float position = 29.8f;
    return sorted[29] + (sorted[30] - sorted[29]) * (position - 29.0f);
}

}  // namespace

VadResult detect_speech(const int16_t *pcm) {
    VadResult result{false, -1, 0.001f, 0.0f};
    if (!pcm) return result;
    float rms[kVadFrames]{};
    float z[2][2]{};
    for (int frame = 0; frame < kVadFrames; ++frame) {
        float energy = 0.0f;
        for (int n = 0; n < kVadFrameSamples; ++n) {
            float x = static_cast<float>(pcm[frame * kVadFrameSamples + n]) / 32768.0f;
            for (int stage = 0; stage < 2; ++stage) {
                const float *c = kSos[stage];
                const float y = c[0] * x + z[stage][0];
                z[stage][0] = c[1] * x - c[4] * y + z[stage][1];
                z[stage][1] = c[2] * x - c[5] * y;
                x = y;
            }
            energy += x * x;
        }
        rms[frame] = std::sqrt(energy / kVadFrameSamples);
    }
    result.noise_floor = percentile20(rms);
    result.threshold = std::max(0.001f, result.noise_floor * 3.0f);
    for (int frame = 0; frame <= kVadFrames - kVadMinActiveFrames; ++frame) {
        if (rms[frame] > result.threshold &&
            rms[frame + 1] > result.threshold &&
            rms[frame + 2] > result.threshold) {
            result.detected = true;
            result.start_sample = frame * kVadFrameSamples;
            break;
        }
    }
    return result;
}

bool extract_features(const int16_t *pcm, float *features, VadResult *vad) {
    if (!pcm || !features || !vad) return false;
    initialize_tables();
    *vad = detect_speech(pcm);
    int source_start = 0;
    int target_start = 0;
    if (vad->detected) {
        source_start = std::max(0, vad->start_sample - kPreRollSamples);
        target_start = kTargetStartSamples;
    }

    float real[kFftLength];
    float imag[kFftLength];
    float power[kSpectrumBins];
    for (int frame = 0; frame < kFrames; ++frame) {
        const int frame_base = frame * kFrameStep;
        for (int j = 0; j < kFftLength; ++j) {
            const int aligned_index = frame_base + j;
            const int source_index = aligned_index - target_start + source_start;
            const bool valid = aligned_index >= target_start &&
                source_index >= 0 && source_index < kAudioSamples;
            real[j] = (valid ? static_cast<float>(pcm[source_index]) / 32768.0f : 0.0f)
                * g_hann[j];
            imag[j] = 0.0f;
        }
        fft512(real, imag);
        for (int k = 0; k < kSpectrumBins; ++k) {
            power[k] = real[k] * real[k] + imag[k] * imag[k];
        }
        for (int m = 0; m < kMelBins; ++m) {
            float mel = 0.0f;

            for (int k = g_mel_start[m];
                k < g_mel_end[m];
                ++k) {

                mel += power[k] * kMelWeights[m][k];
            }

            features[frame * kMelBins + m] =
                (std::log(std::max(mel, kLogFloor))
                - kMean) / kStd;
        }
    }
    return true;
}
}  // namespace command_features
