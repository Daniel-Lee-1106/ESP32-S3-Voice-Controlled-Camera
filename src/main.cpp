
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <limits.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "esp_err.h"
#include "esp_log.h"
#include "esp_heap_caps.h"

#include "driver/i2s_std.h"

#include "esp_afe_sr_iface.h"
#include "esp_afe_sr_models.h"
#include "esp_afe_config.h"
#include "esp_mn_iface.h"
#include "esp_mn_models.h"
#include "esp_mn_speech_commands.h"
#include "model_path.h"
#include "wifi_test.h"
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

// Forward declaration
static void send_camera_command(CameraCommand cmd);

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

        afe_handle->feed(afe_data, pcm);
    }
}

static void detect_task(void *arg)
{
    char *model_name = esp_srmodel_filter(
        models,
        ESP_MN_PREFIX,
        ESP_MN_ENGLISH
    );

    if (!model_name) {
        ESP_LOGE(TAG, "English MultiNet model not found");
        vTaskDelete(nullptr);
        return;
    }

    ESP_LOGI(TAG, "MultiNet model: %s", model_name);

    esp_mn_iface_t *multinet =
        esp_mn_handle_from_name(model_name);

    if (!multinet) {
        ESP_LOGE(TAG, "MultiNet interface unavailable");
        vTaskDelete(nullptr);
        return;
    }

    model_iface_data_t *model =
        multinet->create(model_name, 6000);

    if (!model) {
        ESP_LOGE(TAG, "MultiNet initialization failed");
        vTaskDelete(nullptr);
        return;
    }

    // MultiNet6 supports English text commands.
    char command_pic[] = "TAKE A PICTURE";
    char command_camera_off[] = "CLOSE CAMERA";
    char command_next[] = "NEXT MODE";
    char command_camera_on[] = "OPEN CAMERA";

    ESP_ERROR_CHECK(esp_mn_commands_alloc(multinet, model));
    ESP_ERROR_CHECK(esp_mn_commands_clear());
    ESP_ERROR_CHECK(esp_mn_commands_add(1, command_pic));
    ESP_ERROR_CHECK(esp_mn_commands_add(2, command_camera_off));
    ESP_ERROR_CHECK(esp_mn_commands_add(3, command_next));
    ESP_ERROR_CHECK(esp_mn_commands_add(4, command_camera_on));

    esp_mn_error_t *command_errors =
        esp_mn_commands_update();

    if (command_errors != nullptr) {
        ESP_LOGE(TAG, "MultiNet command update failed");
        vTaskDelete(nullptr);
        return;
    }

    multinet->print_active_speech_commands(model);

    int mn_samples = multinet->get_samp_chunksize(model);
    int afe_samples = afe_handle->get_fetch_chunksize(afe_data);

    if (mn_samples != afe_samples) {
        ESP_LOGE(TAG, "AFE/MultiNet frame size mismatch");
        vTaskDelete(nullptr);
        return;
    }

    bool awake = false;

    ESP_LOGI(TAG, "Say: Hi ESP");

    while (true) {
        afe_fetch_result_t *result =
            afe_handle->fetch(afe_data);

        if (!result || result->ret_value == ESP_FAIL) {
            ESP_LOGE(TAG, "AFE fetch failed");
            break;
        }

        if (result->wakeup_state == WAKENET_DETECTED) {
            ESP_LOGI(TAG, "Wake word detected!");
            ESP_LOGI(TAG, "Listening for English command...");
            multinet->clean(model);
            awake = true;
        }

        if (!awake) {
            continue;
        }

        esp_mn_state_t state =
            multinet->detect(model, result->data);

        if (state == ESP_MN_STATE_DETECTED) {
            esp_mn_results_t *recognized =
                multinet->get_results(model);

            if (recognized && recognized->num > 0) {
                int command_id = recognized->command_id[0];

                if (command_id == 1) {
                    ESP_LOGI(TAG, "Recognized: TAKE_PICTURE");
                    send_camera_command(CAMERA_CMD_TAKE_PICTURE);
                } else if (command_id == 2) {
                    ESP_LOGI(TAG, "Recognized: CAMERA_CLOSE");
                    send_camera_command(CAMERA_CMD_CLOSE);
                } else if (command_id == 3) {
                    ESP_LOGI(TAG, "Recognized: NEXT_MODE");
                    send_camera_command(CAMERA_CMD_NEXT_MODE);
                } else if (command_id == 4) {
                    ESP_LOGI(TAG, "Recognized: CAMERA_OPEN");
                    send_camera_command(CAMERA_CMD_OPEN);
                } else {
                    ESP_LOGI(TAG, "Recognized ID: %d", command_id);
                }

            }
            awake = false;
            multinet->clean(model);
            afe_handle->enable_wakenet(afe_data);

            ESP_LOGI(TAG, "Say: Hi ESP");
            continue;
        }

        if (state == ESP_MN_STATE_TIMEOUT) {
            awake = false;
            afe_handle->enable_wakenet(afe_data);
            ESP_LOGI(TAG, "Say: Hi ESP");
        }
    }

    multinet->destroy(model);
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

        // Store the result of camera operations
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
            ESP_LOGE(
                TAG,
                "Camera command %d failed: %s",
                static_cast<int>(cmd),
                esp_err_to_name(err)
            );
        }
    }
}


static void send_camera_command(CameraCommand cmd)
{
    if (camera_command_queue == nullptr) {
        ESP_LOGE(TAG, "Camera command queue unavailable");
        return;
    }

    if (xQueueSend(camera_command_queue, &cmd, 0) != pdTRUE) {
        ESP_LOGW(TAG, "Camera command queue is full");
    }
}


extern "C" void app_main(void)
{
    ESP_LOGI(TAG, "Starting ESP32-S3 English Voice AI");

    ESP_LOGI(TAG, "Free PSRAM: %u bytes",
             (unsigned)heap_caps_get_free_size(
                 MALLOC_CAP_SPIRAM
             ));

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
    ESP_LOGI(TAG, "Camera is OFF. Say OPEN CAMERA to start.");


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
