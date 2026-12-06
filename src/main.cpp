
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <limits.h>
#include <atomic>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "esp_err.h"
#include "esp_log.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"

#include "driver/i2s_std.h"

#include "esp_afe_sr_iface.h"
#include "esp_afe_sr_models.h"
#include "esp_afe_config.h"
#include "model_path.h"
#include "audio_capture.h"
#include "cnn_inference.h"
#include "wifi_server.h"
#include "freertos/queue.h"

static const char *TAG = "VOICE_AI";

// Camera control commands
enum CameraCommand {
    CAMERA_CMD_OPEN,
    CAMERA_CMD_CLOSE,
    CAMERA_CMD_NEXT_MODE,
    CAMERA_CMD_TAKE_PICTURE
};

// Camera command queue
static QueueHandle_t camera_command_queue = nullptr;

// Camera integration settings. Disable actions for a dry-run test.
static constexpr bool CAMERA_ACTIONS_ENABLED = true;
static constexpr float CAMERA_MIN_CONFIDENCE = 0.45f;
static constexpr float CAMERA_MIN_MARGIN = 0.12f;

// Camera commands are queued, never executed in the CNN task.
static bool send_camera_command(CameraCommand cmd);
static void dispatch_camera_prediction(const command_cnn::Prediction &prediction);

// INMP441 microphone wiring
static constexpr gpio_num_t MIC_BCLK = GPIO_NUM_41;
static constexpr gpio_num_t MIC_WS   = GPIO_NUM_42;
static constexpr gpio_num_t MIC_SD   = GPIO_NUM_39;

static constexpr uint32_t SAMPLE_RATE = 16000;
static constexpr int I2S_BUFFER_SAMPLES = 512;

static i2s_chan_handle_t rx_channel = nullptr;
static const esp_afe_sr_iface_t *afe_handle = nullptr;
static esp_afe_sr_data_t *afe_data = nullptr;
static srmodel_list_t *models = nullptr;
static TaskHandle_t cnn_task_handle = nullptr;
static std::atomic<bool> cnn_busy{false};

static void init_microphone()
{
    i2s_chan_config_t channel_config =
        I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_MASTER);

    ESP_ERROR_CHECK(i2s_new_channel(
        &channel_config,
        nullptr,
        &rx_channel
    ));

    i2s_std_config_t std_config = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
            I2S_DATA_BIT_WIDTH_32BIT,
            I2S_SLOT_MODE_MONO
        ),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = MIC_BCLK,
            .ws = MIC_WS,
            .dout = I2S_GPIO_UNUSED,
            .din = MIC_SD,
            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv = false,
            },
        },
    };

    // L/R is connected to GND: use left channel
    std_config.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;

    ESP_ERROR_CHECK(i2s_channel_init_std_mode(
        rx_channel,
        &std_config
    ));

    ESP_ERROR_CHECK(i2s_channel_enable(rx_channel));

    ESP_LOGI(TAG, "I2S microphone initialized");
}

static void feed_task(void *arg)
{
    const int frame_samples =
        afe_handle->get_feed_chunksize(afe_data);

    const int channels =
        afe_handle->get_feed_channel_num(afe_data);

    ESP_LOGI(TAG, "AFE feed samples=%d channels=%d",
             frame_samples, channels);

    if (channels != 1) {
        ESP_LOGE(TAG, "Expected one AFE microphone channel");
        vTaskDelete(nullptr);
        return;
    }

    int16_t *pcm = (int16_t *)malloc(
        frame_samples * sizeof(int16_t)
    );

    int32_t *raw = (int32_t *)malloc(
        I2S_BUFFER_SAMPLES * sizeof(int32_t)
    );

    if (!pcm || !raw) {
        ESP_LOGE(TAG, "Audio buffer allocation failed");
        free(pcm);
        free(raw);
        vTaskDelete(nullptr);
        return;
    }

    while (true) {
        int filled = 0;

        while (filled < frame_samples) {
            int wanted = frame_samples - filled;

            if (wanted > I2S_BUFFER_SAMPLES) {
                wanted = I2S_BUFFER_SAMPLES;
            }

            size_t bytes_read = 0;

            esp_err_t err = i2s_channel_read(
                rx_channel,
                raw,
                wanted * sizeof(int32_t),
                &bytes_read,
                pdMS_TO_TICKS(1000)
            );

            if (err != ESP_OK) {
                ESP_LOGW(TAG, "I2S read failed: %s",
                         esp_err_to_name(err));
                continue;
            }

            int received = bytes_read / sizeof(int32_t);

            if (received == 0) {
                continue;
            }

            for (int i = 0; i < received; ++i) {
                // Convert left-aligned I2S microphone data
                // into signed 16-bit PCM.
                int32_t sample = raw[i] >> 14;

                if (sample > INT16_MAX) {
                    sample = INT16_MAX;
                } else if (sample < INT16_MIN) {
                    sample = INT16_MIN;
                }

                pcm[filled++] = (int16_t)sample;
            }
        }

        command_audio_on_pcm(pcm, frame_samples);
        afe_handle->feed(afe_data, pcm);
    }
}

static void cnn_task(void *arg)
{
    int16_t *snapshot = static_cast<int16_t *>(heap_caps_malloc(
        COMMAND_PCM_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!snapshot) {
        ESP_LOGE(TAG, "CNN snapshot allocation failed");
        vTaskDelete(nullptr);
        return;
    }
    ESP_LOGI(TAG, "CNN task ready; camera actions %s",
             CAMERA_ACTIONS_ENABLED ? "enabled" : "dry-run only");
    while (true) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        xSemaphoreTake(command_publish_mutex, portMAX_DELAY);
        memcpy(snapshot, command_published_buffer, COMMAND_PCM_BYTES);
        xSemaphoreGive(command_publish_mutex);

        const int64_t started = esp_timer_get_time();
        const auto prediction = command_cnn::predict(snapshot);
        const int64_t total_us = esp_timer_get_time() - started;
        if (prediction.valid) {
            ESP_LOGI(TAG, "CNN raw=%s, final=%s, VAD=%d",
                     command_cnn::label(prediction.raw_class),
                     command_cnn::label(prediction.final_class),
                     prediction.vad_detected);
            for (int i = 0; i < 5; ++i) {
                ESP_LOGI(TAG, "CNN score %s=%.4f",
                         command_cnn::label(i), prediction.scores[i]);
            }
            ESP_LOGI(TAG, "Timing features=%.1f ms, CNN=%.1f ms, total=%.1f ms",
                     prediction.features_us / 1000.0,
                     prediction.inference_us / 1000.0, total_us / 1000.0);
            dispatch_camera_prediction(prediction);
        } else {
            ESP_LOGE(TAG, "CNN prediction failed");
        }
        // Re-enable WakeNet only after inference completes.
        cnn_busy.store(false);
        afe_handle->enable_wakenet(afe_data);
        ESP_LOGI(TAG, "Say: Hi ESP");
    }
}

static void detect_task(void *arg)
{
    bool waiting_for_recording = false;
    uint32_t previous_version = command_published_version.load();
    ESP_LOGI(TAG, "Say: Hi ESP");
    while (true) {
        afe_fetch_result_t *result = afe_handle->fetch(afe_data);
        if (!result || result->ret_value == ESP_FAIL) {
            ESP_LOGE(TAG, "AFE fetch failed");
            break;
        }
        if (waiting_for_recording &&
            command_published_version.load() != previous_version) {
            previous_version = command_published_version.load();
            waiting_for_recording = false;
            ESP_LOGI(TAG, "WAV ready at /command.wav; running CNN locally");
            if (cnn_task_handle) xTaskNotifyGive(cnn_task_handle);
        }
        if (result->wakeup_state == WAKENET_DETECTED &&
            !waiting_for_recording && !cnn_busy.load()) {
            cnn_busy.store(true);
            afe_handle->disable_wakenet(afe_data);
            if (command_audio_request_capture()) {
                waiting_for_recording = true;
                ESP_LOGI(TAG, "Wake word detected; speak a command now");

                // Visual feedback for successful wake-up
                wake_led_blink();
            } else {
                cnn_busy.store(false);
                afe_handle->enable_wakenet(afe_data);
            }
        }
    }
    vTaskDelete(nullptr);
}

static void camera_control_task(void *arg)
{
    CameraCommand cmd;

    while (true) {
        if (xQueueReceive(
                camera_command_queue,
                &cmd,
                portMAX_DELAY) != pdTRUE) {
            continue;
        }

        ESP_LOGI(TAG, "Camera action started: %d", static_cast<int>(cmd));

        // Camera functions already use their own mutex for HTTP/stream safety.
        esp_err_t err = ESP_OK;

        switch (cmd) {
            case CAMERA_CMD_OPEN:
                err = camera_test_start();
                break;

            case CAMERA_CMD_CLOSE:
                err = camera_test_stop();
                break;

            case CAMERA_CMD_NEXT_MODE:
                camera_next_mode();
                break;

            case CAMERA_CMD_TAKE_PICTURE:
                err = camera_take_picture();
                break;
        }

        // Report camera operation failures
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "Camera action %d failed: %s",
                     static_cast<int>(cmd), esp_err_to_name(err));
        } else {
            // NEXT_MODE reports sensor errors internally in camera_next_mode().
            ESP_LOGI(TAG, "Camera action finished: %d", static_cast<int>(cmd));
        }
    }
}


static bool send_camera_command(CameraCommand cmd)
{
    if (camera_command_queue == nullptr) {
        ESP_LOGE(TAG, "Camera command queue unavailable");
        return false;
    }

    if (xQueueSend(camera_command_queue, &cmd, 0) != pdTRUE) {
        ESP_LOGW(TAG, "Camera command queue is full");
        return false;
    }
    return true;
}

static void dispatch_camera_prediction(const command_cnn::Prediction &prediction)
{
    if (!prediction.valid || !prediction.vad_detected ||
        prediction.final_class == 4) {
        ESP_LOGI(TAG, "Camera action skipped: silence or no speech");
        return;
    }

    // V6.2 labels: 0=open, 1=close, 2=next, 3=picture, 4=silence.
    const int cls = prediction.final_class;
    if (cls < 0 || cls > 3) {
        ESP_LOGW(TAG, "Camera action skipped: invalid class %d", cls);
        return;
    }

    const float confidence = prediction.scores[cls];
    float runner_up = 0.0f;
    for (int i = 0; i < 5; ++i) {
        if (i != cls && prediction.scores[i] > runner_up) {
            runner_up = prediction.scores[i];
        }
    }
    const float margin = confidence - runner_up;
    if (confidence < CAMERA_MIN_CONFIDENCE ||
        margin < CAMERA_MIN_MARGIN) {
        ESP_LOGW(TAG,
                 "Camera action rejected: label=%s score=%.4f margin=%.4f",
                 command_cnn::label(cls), confidence, margin);
        return;
    }

    CameraCommand cmd;
    switch (cls) {
        case 0: cmd = CAMERA_CMD_OPEN; break;
        case 1: cmd = CAMERA_CMD_CLOSE; break;
        case 2: cmd = CAMERA_CMD_NEXT_MODE; break;
        case 3: cmd = CAMERA_CMD_TAKE_PICTURE; break;
        default: return;
    }

    if (!CAMERA_ACTIONS_ENABLED) {
        ESP_LOGI(TAG, "Camera dry run: label=%s score=%.4f margin=%.4f",
                 command_cnn::label(cls), confidence, margin);
        return;
    }

    if (send_camera_command(cmd)) {
        ESP_LOGI(TAG, "Camera action queued: %s score=%.4f margin=%.4f",
                 command_cnn::label(cls), confidence, margin);
    }
}


extern "C" void app_main(void)
{
    ESP_LOGI(TAG, "Starting ESP32-S3 English Voice AI");

    ESP_LOGI(TAG, "Free PSRAM: %u bytes",
             (unsigned)heap_caps_get_free_size(
                 MALLOC_CAP_SPIRAM
             ));

    ESP_ERROR_CHECK(command_audio_init());
    init_microphone();
    wifi_test_start();

    // Initialize the camera indicator LED (OFF by default)
    camera_led_init();
    ESP_ERROR_CHECK(camera_photo_storage_init());

    // Create the camera command queue
    camera_command_queue = xQueueCreate(
        5,
        sizeof(CameraCommand)
    );

    if (camera_command_queue == nullptr) {
        ESP_LOGE(TAG, "Failed to create camera command queue");
        return;
    }

    // Create a dedicated camera control task
    BaseType_t camera_task_result = xTaskCreate(
        camera_control_task,
        "camera_control",
        6144,
        nullptr,
        4,
        nullptr
    );

    if (camera_task_result != pdPASS) {
        ESP_LOGE(TAG, "Failed to create camera control task");
        vQueueDelete(camera_command_queue);
        camera_command_queue = nullptr;
        return;
    }

    ESP_LOGI(TAG, "Camera control task ready");
    ESP_LOGI(TAG, "CNN local inference: camera commands %s",
             CAMERA_ACTIONS_ENABLED ? "enabled" : "dry-run only");


    models = esp_srmodel_init("model");

    if (!models) {
        ESP_LOGE(TAG, "ESP-SR models not available");
        return;
    }

    afe_config_t *config = afe_config_init(
        "M",
        models,
        AFE_TYPE_SR,
        AFE_MODE_LOW_COST
    );

    if (!config) {
        ESP_LOGE(TAG, "AFE configuration failed");
        return;
    }

    // Keep AFE and WakeNet; command recording uses a fixed three-second window.
    ESP_LOGI(TAG, "Command recording mode: fixed 3000 ms (no AFE end-of-speech stop)");

    afe_handle = esp_afe_handle_from_config(config);

    if (!afe_handle) {
        ESP_LOGE(TAG, "AFE interface failed");
        afe_config_free(config);
        return;
    }

    afe_data = afe_handle->create_from_config(config);
    afe_config_free(config);

    if (!afe_data) {
        ESP_LOGE(TAG, "AFE creation failed");
        return;
    }

    if (!command_cnn::initialize()) {
        ESP_LOGE(TAG, "CNN initialization failed; audio tasks not started");
        return;
    }

    // Start inference before audio tasks to avoid missing the first recording.
    if (xTaskCreatePinnedToCore(
            cnn_task, "cnn_inference", 16384, nullptr, 3,
            &cnn_task_handle, 1) != pdPASS) {
        ESP_LOGE(TAG, "Failed to start CNN task");
        return;
    }

    xTaskCreatePinnedToCore(
        feed_task,
        "audio_feed",
        8192,
        nullptr,
        5,
        nullptr,
        0
    );

    xTaskCreatePinnedToCore(
        detect_task,
        "voice_detect",
        12288,
        nullptr,
        5,
        nullptr,
        1
    );
}
