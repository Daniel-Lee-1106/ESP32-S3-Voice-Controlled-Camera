#pragma once

#include <cstdint>
#include <cstring>

#include "driver/gpio.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

static constexpr uint32_t DATASET_SAMPLE_RATE = 16000;
static constexpr size_t DATASET_RECORD_SECONDS = 3;
static constexpr size_t DATASET_TOTAL_SAMPLES =
    DATASET_SAMPLE_RATE * DATASET_RECORD_SECONDS;
static constexpr gpio_num_t DATASET_LED_PIN = GPIO_NUM_21;

static const char *DATASET_TAG = "AUDIO_DATASET";
static int16_t *dataset_audio = nullptr;
static SemaphoreHandle_t dataset_mutex = nullptr;
static SemaphoreHandle_t dataset_done = nullptr;
static size_t dataset_samples_written = 0;
static bool dataset_recording = false;

static esp_err_t dataset_init()
{
    dataset_mutex = xSemaphoreCreateMutex();
    dataset_done = xSemaphoreCreateBinary();
    if (!dataset_mutex || !dataset_done) {
        return ESP_ERR_NO_MEM;
    }

    dataset_audio = static_cast<int16_t *>(heap_caps_malloc(
        DATASET_TOTAL_SAMPLES * sizeof(int16_t),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!dataset_audio) {
        ESP_LOGE(DATASET_TAG, "Failed to allocate recording buffer in PSRAM");
        return ESP_ERR_NO_MEM;
    }

    gpio_config_t led = {};
    led.pin_bit_mask = 1ULL << DATASET_LED_PIN;
    led.mode = GPIO_MODE_OUTPUT;
    led.pull_up_en = GPIO_PULLUP_DISABLE;
    led.pull_down_en = GPIO_PULLDOWN_DISABLE;
    led.intr_type = GPIO_INTR_DISABLE;
    esp_err_t err = gpio_config(&led);
    if (err != ESP_OK) return err;
    err = gpio_set_level(DATASET_LED_PIN, 0);
    if (err != ESP_OK) return err;

    ESP_LOGI(DATASET_TAG, "Recorder ready: %u Hz, %u seconds, %u bytes",
             (unsigned)DATASET_SAMPLE_RATE,
             (unsigned)DATASET_RECORD_SECONDS,
             (unsigned)(DATASET_TOTAL_SAMPLES * sizeof(int16_t)));
    return ESP_OK;
}

// Called ONLY by the I2S reader task, with mono signed 16-bit PCM.
static void dataset_push_pcm(const int16_t *samples, size_t count)
{
    if (!dataset_mutex || !samples || count == 0) {
        return;
    }

    // A short mutex protects the recording buffer and its write index.
    if (xSemaphoreTake(dataset_mutex, pdMS_TO_TICKS(20)) != pdTRUE) {
        ESP_LOGW(DATASET_TAG, "Recording buffer busy; audio chunk skipped");
        return;
    }

    bool finished = false;
    if (dataset_recording) {
        const size_t remaining = DATASET_TOTAL_SAMPLES - dataset_samples_written;
        const size_t to_copy = count < remaining ? count : remaining;
        memcpy(dataset_audio + dataset_samples_written,
               samples, to_copy * sizeof(int16_t));
        dataset_samples_written += to_copy;

        if (dataset_samples_written == DATASET_TOTAL_SAMPLES) {
            dataset_recording = false;
            gpio_set_level(DATASET_LED_PIN, 0);
            finished = true;
        }
    }

    xSemaphoreGive(dataset_mutex);
    if (finished) {
        xSemaphoreGive(dataset_done);
    }
}

static void wav_write_u16(uint8_t *p, uint16_t value)
{
    p[0] = static_cast<uint8_t>(value);
    p[1] = static_cast<uint8_t>(value >> 8);
}

static void wav_write_u32(uint8_t *p, uint32_t value)
{
    p[0] = static_cast<uint8_t>(value);
    p[1] = static_cast<uint8_t>(value >> 8);
    p[2] = static_cast<uint8_t>(value >> 16);
    p[3] = static_cast<uint8_t>(value >> 24);
}

static void dataset_make_wav_header(uint8_t header[44])
{
    const uint32_t audio_bytes =
        static_cast<uint32_t>(DATASET_TOTAL_SAMPLES * sizeof(int16_t));
    memset(header, 0, 44);
    memcpy(header, "RIFF", 4);
    wav_write_u32(header + 4, 36 + audio_bytes);
    memcpy(header + 8, "WAVE", 4);
    memcpy(header + 12, "fmt ", 4);
    wav_write_u32(header + 16, 16);       // PCM format chunk length
    wav_write_u16(header + 20, 1);        // Uncompressed PCM
    wav_write_u16(header + 22, 1);        // Mono
    wav_write_u32(header + 24, DATASET_SAMPLE_RATE);
    wav_write_u32(header + 28, DATASET_SAMPLE_RATE * 2);
    wav_write_u16(header + 32, 2);        // Bytes per sample frame
    wav_write_u16(header + 34, 16);       // Bits per sample
    memcpy(header + 36, "data", 4);
    wav_write_u32(header + 40, audio_bytes);
}

static esp_err_t dataset_record_handler(httpd_req_t *req)
{
    if (!dataset_audio || !dataset_mutex || !dataset_done) {
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR,
                                   "Recorder not initialized");
    }

    if (xSemaphoreTake(dataset_mutex, pdMS_TO_TICKS(1000)) != pdTRUE) {
        httpd_resp_set_status(req, "503 Service Unavailable");
        return httpd_resp_sendstr(req, "Recorder busy");
    }

    if (dataset_recording) {
        xSemaphoreGive(dataset_mutex);
        httpd_resp_set_status(req, "409 Conflict");
        return httpd_resp_sendstr(req, "Recording already in progress");
    }

    // Discard any completion signal left from an earlier recording.
    xSemaphoreTake(dataset_done, 0);
    dataset_samples_written = 0;
    dataset_recording = true;
    gpio_set_level(DATASET_LED_PIN, 1);
    xSemaphoreGive(dataset_mutex);

    ESP_LOGI(DATASET_TAG, "Recording started");

    // The audio task fills the buffer while the HTTP handler waits.
    if (xSemaphoreTake(dataset_done, pdMS_TO_TICKS(6000)) != pdTRUE) {
        xSemaphoreTake(dataset_mutex, portMAX_DELAY);
        dataset_recording = false;
        gpio_set_level(DATASET_LED_PIN, 0);
        xSemaphoreGive(dataset_mutex);
        ESP_LOGE(DATASET_TAG, "Recording timed out");
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR,
                                   "Recording timed out");
    }

    uint8_t header[44];
    dataset_make_wav_header(header);
    httpd_resp_set_type(req, "audio/wav");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    httpd_resp_set_hdr(req, "Content-Disposition",
                       "attachment; filename=\"command.wav\"");

    esp_err_t err = httpd_resp_send_chunk(
        req, reinterpret_cast<const char *>(header), sizeof(header));

    const uint8_t *bytes = reinterpret_cast<const uint8_t *>(dataset_audio);
    const size_t total_bytes = DATASET_TOTAL_SAMPLES * sizeof(int16_t);
    for (size_t offset = 0; err == ESP_OK && offset < total_bytes; offset += 2048) {
        const size_t remaining = total_bytes - offset;
        const size_t chunk = remaining < 2048 ? remaining : 2048;
        err = httpd_resp_send_chunk(
            req, reinterpret_cast<const char *>(bytes + offset), chunk);
    }

    if (err == ESP_OK) {
        err = httpd_resp_send_chunk(req, nullptr, 0);
    }
    ESP_LOGI(DATASET_TAG, "Recording sent (%u bytes PCM): %s",
             (unsigned)total_bytes, esp_err_to_name(err));
    return err;
}
