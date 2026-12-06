#include "cnn_inference.h"
#include "model_data.h"

#include <cmath>
#include <cstring>
#include <new>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
// #include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
namespace command_cnn {
namespace {
static const char *TAG = "COMMAND_CNN";
constexpr int kClasses = 5;
constexpr size_t kArenaBytes = 1024 * 1024;
const char *kLabels[kClasses] = {
    "open_camera", "close_camera", "next_mode", "take_picture", "silence"
};
using Resolver = tflite::MicroMutableOpResolver<8>;
Resolver *g_resolver = nullptr;
tflite::MicroInterpreter *g_interpreter = nullptr;
uint8_t *g_arena = nullptr;
float *g_features = nullptr;
TfLiteTensor *g_input = nullptr;
TfLiteTensor *g_output = nullptr;

bool add_ops(Resolver &resolver) {
    // These eight operator types were extracted from the supplied TFLite model.
    return resolver.AddConv2D() == kTfLiteOk &&
           resolver.AddMaxPool2D() == kTfLiteOk &&
           resolver.AddShape() == kTfLiteOk &&
           resolver.AddStridedSlice() == kTfLiteOk &&
           resolver.AddPack() == kTfLiteOk &&
           resolver.AddReshape() == kTfLiteOk &&
           resolver.AddFullyConnected() == kTfLiteOk &&
           resolver.AddSoftmax() == kTfLiteOk;
}

}  // namespace

const char *label(int index) {
    return (index >= 0 && index < kClasses) ? kLabels[index] : "invalid";
}

bool initialize() {
    if (g_interpreter) return true;
    const tflite::Model *model = tflite::GetModel(g_command_cnn_model);
    if (!model || model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "TFLite schema version mismatch");
        return false;
    }
    g_resolver = new (std::nothrow) Resolver();
    if (!g_resolver || !add_ops(*g_resolver)) {
        ESP_LOGE(TAG, "Failed to register TFLM operators");
        return false;
    }
    g_arena = static_cast<uint8_t *>(heap_caps_aligned_alloc(
        16, kArenaBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    g_features = static_cast<float *>(heap_caps_malloc(
        command_features::kFeatureCount * sizeof(float),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!g_arena || !g_features) {
        ESP_LOGE(TAG, "PSRAM allocation failed for CNN");
        return false;
    }
    g_interpreter = new (std::nothrow) tflite::MicroInterpreter(
        model, *g_resolver, g_arena, kArenaBytes);
    if (!g_interpreter || g_interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors failed; inspect TFLM operator logs");
        return false;
    }
    g_input = g_interpreter->input(0);
    g_output = g_interpreter->output(0);
    if (!g_input || !g_output || g_input->type != kTfLiteInt8 ||
        g_output->type != kTfLiteInt8 ||
        g_input->dims->size != 4 || g_input->dims->data[0] != 1 ||
        g_input->dims->data[1] != 186 || g_input->dims->data[2] != 40 ||
        g_input->dims->data[3] != 1 ||
        g_output->dims->size != 2 || g_output->dims->data[1] != kClasses ||
        g_input->params.scale <= 0.0f || g_output->params.scale <= 0.0f) {
        ESP_LOGE(TAG, "Unexpected TFLite input/output tensors");
        return false;
    }
    ESP_LOGI(TAG, "Model bytes=%u, arena=%u, arena used=%u",
             static_cast<unsigned>(g_command_cnn_model_len),
             static_cast<unsigned>(kArenaBytes),
             static_cast<unsigned>(g_interpreter->arena_used_bytes()));
    ESP_LOGI(TAG, "Input scale=%.9f zero=%d", g_input->params.scale,
             g_input->params.zero_point);
    return true;
}

Prediction predict(const int16_t *pcm) {
    Prediction result{};
    result.valid = false;
    result.raw_class = -1;
    result.final_class = -1;
    if (!g_interpreter || !pcm) return result;
    command_features::VadResult vad{};
    const int64_t start = esp_timer_get_time();
    if (!command_features::extract_features(pcm, g_features, &vad)) return result;
    result.features_us = esp_timer_get_time() - start;
    result.vad_detected = vad.detected;
    ESP_LOGI(TAG, "VAD detected=%d, start_sample=%d, threshold=%.6f",
             vad.detected, vad.start_sample, vad.threshold);
    const float scale = g_input->params.scale;
    const int zero = g_input->params.zero_point;
    for (int i = 0; i < command_features::kFeatureCount; ++i) {
        // NumPy rint uses ties-to-even; nearbyintf matches the default FE_TONEAREST.
        int q = static_cast<int>(std::nearbyint(g_features[i] / scale + zero));
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        g_input->data.int8[i] = static_cast<int8_t>(q);
    }
    const int64_t inference_start = esp_timer_get_time();
    if (g_interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "TFLM Invoke failed");
        return result;
    }
    result.inference_us = esp_timer_get_time() - inference_start;
    float best = -1.0e30f;
    for (int i = 0; i < kClasses; ++i) {
        result.scores[i] =
            (static_cast<int>(g_output->data.int8[i]) - g_output->params.zero_point)
            * g_output->params.scale;
        if (result.scores[i] > best) {
            best = result.scores[i];
            result.raw_class = i;
        }
    }
    result.final_class = vad.detected ? result.raw_class : 4;
    result.valid = true;
    return result;
}
}  // namespace command_cnn
