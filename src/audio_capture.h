#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

static constexpr size_t COMMAND_SAMPLE_RATE = 16000;
static constexpr size_t COMMAND_SAMPLE_COUNT = COMMAND_SAMPLE_RATE * 3;
static constexpr size_t COMMAND_PCM_BYTES = COMMAND_SAMPLE_COUNT * sizeof(int16_t);

static const char *AUDIO_TAG = "COMMAND_AUDIO";
static int16_t *command_capture_buffer = nullptr;
static int16_t *command_published_buffer = nullptr;
static SemaphoreHandle_t command_publish_mutex = nullptr;
static std::atomic<bool> command_capture_requested{false};
static std::atomic<bool> command_capture_active{false};
static std::atomic<uint32_t> command_published_version{0};
static size_t command_capture_samples = 0;

static esp_err_t command_audio_init()
{
    command_capture_buffer = static_cast<int16_t *>(heap_caps_malloc(
        COMMAND_PCM_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    command_published_buffer = static_cast<int16_t *>(heap_caps_malloc(
        COMMAND_PCM_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    command_publish_mutex = xSemaphoreCreateMutex();

    if (!command_capture_buffer || !command_published_buffer ||
        !command_publish_mutex) {
        ESP_LOGE(AUDIO_TAG, "Failed to allocate command audio buffers");
        return ESP_ERR_NO_MEM;
    }

    ESP_LOGI(AUDIO_TAG, "Allocated two 3-second PCM buffers in PSRAM");
    return ESP_OK;
}

static bool command_audio_request_capture()
{
    if (command_capture_active.load() || command_capture_requested.load()) {
        return false;
    }
    command_capture_requested.store(true);
    return true;
}

// Called only by the I2S feed task, after PCM16 conversion.
// The published buffer is never written by this function.
static void command_audio_on_pcm(const int16_t *pcm, size_t samples)
{
    if (command_capture_requested.exchange(false)) {
        command_capture_samples = 0;
        command_capture_active.store(true);
        ESP_LOGI(AUDIO_TAG, "Command recording started");
    }

    if (!command_capture_active.load()) {
        return;
    }

    const size_t remaining = COMMAND_SAMPLE_COUNT - command_capture_samples;
    const size_t to_copy = samples < remaining ? samples : remaining;
    memcpy(command_capture_buffer + command_capture_samples,
           pcm, to_copy * sizeof(int16_t));
    command_capture_samples += to_copy;

    if (command_capture_samples == COMMAND_SAMPLE_COUNT) {
        xSemaphoreTake(command_publish_mutex, portMAX_DELAY);
        int16_t *old_published = command_published_buffer;
        command_published_buffer = command_capture_buffer;
        command_capture_buffer = old_published;
        const uint32_t version = command_published_version.fetch_add(1) + 1;
        xSemaphoreGive(command_publish_mutex);
        command_capture_active.store(false);
        ESP_LOGI(AUDIO_TAG, "Command recording complete: version=%lu",
                 static_cast<unsigned long>(version));
    }
}

static void command_audio_write_u16(uint8_t *dst, uint16_t value)
{
    dst[0] = static_cast<uint8_t>(value);
    dst[1] = static_cast<uint8_t>(value >> 8);
}

static void command_audio_write_u32(uint8_t *dst, uint32_t value)
{
    dst[0] = static_cast<uint8_t>(value);
    dst[1] = static_cast<uint8_t>(value >> 8);
    dst[2] = static_cast<uint8_t>(value >> 16);
    dst[3] = static_cast<uint8_t>(value >> 24);
}

static esp_err_t command_audio_status_handler(httpd_req_t *req)
{
    char json[128];
    snprintf(json, sizeof(json),
             "{\"version\":%lu,\"recording\":%s,\"requested\":%s}",
             static_cast<unsigned long>(command_published_version.load()),
             command_capture_active.load() ? "true" : "false",
             command_capture_requested.load() ? "true" : "false");
    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    return httpd_resp_sendstr(req, json);
}

static esp_err_t command_audio_wav_handler(httpd_req_t *req)
{
    if (command_published_version.load() == 0) {
        httpd_resp_set_status(req, "404 Not Found");
        return httpd_resp_sendstr(req, "No recorded command available");
    }

    // Snapshot prevents a later wake event from changing data during HTTP send.
    uint8_t *snapshot = static_cast<uint8_t *>(heap_caps_malloc(
        COMMAND_PCM_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!snapshot) {
        httpd_resp_set_status(req, "503 Service Unavailable");
        return httpd_resp_sendstr(req, "Not enough PSRAM for WAV snapshot");
    }

    xSemaphoreTake(command_publish_mutex, portMAX_DELAY);
    memcpy(snapshot, command_published_buffer, COMMAND_PCM_BYTES);
    xSemaphoreGive(command_publish_mutex);

    uint8_t header[44] = {};
    memcpy(header + 0, "RIFF", 4);
    command_audio_write_u32(header + 4, 36 + COMMAND_PCM_BYTES);
    memcpy(header + 8, "WAVEfmt ", 8);
    command_audio_write_u32(header + 16, 16);
    command_audio_write_u16(header + 20, 1);
    command_audio_write_u16(header + 22, 1);
    command_audio_write_u32(header + 24, COMMAND_SAMPLE_RATE);
    command_audio_write_u32(header + 28, COMMAND_SAMPLE_RATE * 2);
    command_audio_write_u16(header + 32, 2);
    command_audio_write_u16(header + 34, 16);
    memcpy(header + 36, "data", 4);
    command_audio_write_u32(header + 40, COMMAND_PCM_BYTES);

    httpd_resp_set_type(req, "audio/wav");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    esp_err_t err = httpd_resp_send_chunk(req,
        reinterpret_cast<const char *>(header), sizeof(header));
    if (err == ESP_OK) {
        err = httpd_resp_send_chunk(req,
            reinterpret_cast<const char *>(snapshot), COMMAND_PCM_BYTES);
    }
    if (err == ESP_OK) {
        err = httpd_resp_send_chunk(req, nullptr, 0);
    }
    heap_caps_free(snapshot);
    return err;
}
