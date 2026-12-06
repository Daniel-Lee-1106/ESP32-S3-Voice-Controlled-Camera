#include <cstdint>
#include <cstdlib>
#include <climits>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_err.h"
#include "esp_log.h"
#include "esp_heap_caps.h"
#include "driver/i2s_std.h"

#include "dataset_recorder.h"
#include "wifi_server.h"

static const char *TAG = "AUDIO_DATASET";

// Same INMP441 wiring as the original voice-camera project.
static constexpr gpio_num_t MIC_BCLK = GPIO_NUM_41;
static constexpr gpio_num_t MIC_WS   = GPIO_NUM_42;
static constexpr gpio_num_t MIC_SD   = GPIO_NUM_39;
static constexpr int I2S_BUFFER_SAMPLES = 512;

static i2s_chan_handle_t rx_channel = nullptr;

static void init_microphone()
{
    i2s_chan_config_t channel_config =
        I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_MASTER);

    ESP_ERROR_CHECK(i2s_new_channel(
        &channel_config, nullptr, &rx_channel));

    i2s_std_config_t std_config = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(DATASET_SAMPLE_RATE),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
            I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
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

    // INMP441 L/R is connected to GND: select the left channel.
    std_config.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;

    ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx_channel, &std_config));
    ESP_ERROR_CHECK(i2s_channel_enable(rx_channel));
    ESP_LOGI(TAG, "INMP441 initialized at 16 kHz mono");
}

static void audio_record_task(void *arg)
{
    int32_t *raw = static_cast<int32_t *>(
        malloc(I2S_BUFFER_SAMPLES * sizeof(int32_t)));
    int16_t *pcm = static_cast<int16_t *>(
        malloc(I2S_BUFFER_SAMPLES * sizeof(int16_t)));

    if (!raw || !pcm) {
        ESP_LOGE(TAG, "Audio task allocation failed");
        free(raw);
        free(pcm);
        vTaskDelete(nullptr);
        return;
    }

    while (true) {
        size_t bytes_read = 0;
        const esp_err_t err = i2s_channel_read(
            rx_channel, raw,
            I2S_BUFFER_SAMPLES * sizeof(int32_t),
            &bytes_read, pdMS_TO_TICKS(1000));

        if (err != ESP_OK) {
            ESP_LOGW(TAG, "I2S read failed: %s", esp_err_to_name(err));
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }

        const size_t samples = bytes_read / sizeof(int32_t);
        for (size_t i = 0; i < samples; ++i) {
            // Preserve the PCM conversion from the working voice-camera project.
            int32_t sample = raw[i] >> 14;
            if (sample > INT16_MAX) sample = INT16_MAX;
            if (sample < INT16_MIN) sample = INT16_MIN;
            pcm[i] = static_cast<int16_t>(sample);
        }

        dataset_push_pcm(pcm, samples);
    }
}

extern "C" void app_main(void)
{
    ESP_LOGI(TAG, "Starting ESP32-S3 audio dataset recorder");
    ESP_LOGI(TAG, "Free PSRAM: %u bytes",
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

    ESP_ERROR_CHECK(dataset_init());
    init_microphone();

    const BaseType_t task_ok = xTaskCreatePinnedToCore(
        audio_record_task, "audio_record", 8192,
        nullptr, 5, nullptr, 0);
    if (task_ok != pdPASS) {
        ESP_LOGE(TAG, "Failed to start audio task");
        return;
    }

    wifi_test_start();
    ESP_LOGI(TAG, "Ready: connect to ESP32-Audio-Dataset and open http://192.168.4.1");
}
