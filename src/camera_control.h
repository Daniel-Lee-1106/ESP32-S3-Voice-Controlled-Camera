
#pragma once

#include <atomic>
#include <cstring>
#include "esp_heap_caps.h"
#include "esp_camera.h"
#include "esp_err.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_http_server.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "driver/gpio.h"

static const char *CAM_TAG = "CAMERA_TEST";
static bool camera_ready = false;
static std::atomic<bool> camera_stop_requested{false};

static constexpr gpio_num_t CAMERA_GREEN_LED_PIN  = GPIO_NUM_21; // green LED for camera on
static constexpr gpio_num_t CAMERA_RED_LED_PIN   = GPIO_NUM_1; // red LED for camera off
static constexpr gpio_num_t CAMERA_COUNTDOWN_LED_PIN = GPIO_NUM_38; // yellow LED for counting down

static SemaphoreHandle_t indicator_mutex = nullptr;

static void camera_led_init()
{
    gpio_config_t config = {};

    config.pin_bit_mask =
        (1ULL << CAMERA_GREEN_LED_PIN) |
        (1ULL << CAMERA_RED_LED_PIN) |
        (1ULL << CAMERA_COUNTDOWN_LED_PIN);

    config.mode = GPIO_MODE_OUTPUT;
    config.pull_up_en = GPIO_PULLUP_DISABLE;
    config.pull_down_en = GPIO_PULLDOWN_DISABLE;
    config.intr_type = GPIO_INTR_DISABLE;

    ESP_ERROR_CHECK(gpio_config(&config));

    // Camera is OFF by default
    ESP_ERROR_CHECK(gpio_set_level(CAMERA_GREEN_LED_PIN, 0));
    ESP_ERROR_CHECK(gpio_set_level(CAMERA_RED_LED_PIN, 1));
    ESP_ERROR_CHECK(gpio_set_level(CAMERA_COUNTDOWN_LED_PIN, 0));

    ESP_LOGI(CAM_TAG, "Camera OFF: RED LED ON");

    indicator_mutex = xSemaphoreCreateMutex();
    configASSERT(indicator_mutex != nullptr);
}

static void wake_led_blink()
{
    if (indicator_mutex == nullptr) {
        return;
    }

    // Photo countdown has priority
    if (xSemaphoreTake(indicator_mutex, 0) != pdTRUE) {
        return;
    }

    for (int i = 0; i < 2; ++i) {
        gpio_set_level(CAMERA_COUNTDOWN_LED_PIN, 1);
        vTaskDelay(pdMS_TO_TICKS(100));

        gpio_set_level(CAMERA_COUNTDOWN_LED_PIN, 0);
        vTaskDelay(pdMS_TO_TICKS(100));
    }

    xSemaphoreGive(indicator_mutex);
}


static void camera_led_set(bool camera_on)
{
    ESP_ERROR_CHECK(gpio_set_level(
        CAMERA_GREEN_LED_PIN,
        camera_on ? 1 : 0
    ));

    ESP_ERROR_CHECK(gpio_set_level(
        CAMERA_RED_LED_PIN,
        camera_on ? 0 : 1
    ));

    ESP_LOGI(
        CAM_TAG,
        "Camera %s: %s LED ON",
        camera_on ? "ON" : "OFF",
        camera_on ? "GREEN" : "RED"
    );
}


static SemaphoreHandle_t camera_mutex = nullptr;
static int camera_mode = 0;
static std::atomic<int> camera_countdown{0};

static SemaphoreHandle_t photo_mutex = nullptr;
static uint8_t *latest_photo = nullptr;
static size_t latest_photo_size = 0;
static std::atomic<uint32_t> photo_version{0};

static esp_err_t camera_photo_storage_init()
{
    photo_mutex = xSemaphoreCreateMutex();

    if (photo_mutex == nullptr) {
        ESP_LOGE(CAM_TAG, "Failed to create photo mutex");
        return ESP_ERR_NO_MEM;
    }

    return ESP_OK;
}

static const int camera_effects[4] = {
    0, 2, 1, 6
};

static const char *camera_mode_names[4] = {
    "COLOR",
    "GRAYSCALE",
    "NEGATIVE",
    "SEPIA"
};

// Freenove ESP32-S3 WROOM OV3660 pin configuration
static esp_err_t camera_test_start()
{
    if (camera_mutex == nullptr) {
        camera_mutex = xSemaphoreCreateMutex();
        if (camera_mutex == nullptr) {
            return ESP_ERR_NO_MEM;
        }
    }

    if (xSemaphoreTake(camera_mutex, pdMS_TO_TICKS(5000)) != pdTRUE) {
        ESP_LOGW(CAM_TAG, "Camera busy, cannot open");
        return ESP_ERR_TIMEOUT;
    }

    if (camera_ready) {
        xSemaphoreGive(camera_mutex);
        return ESP_OK;
    }

    camera_config_t config = {};

    config.pin_pwdn = -1;
    config.pin_reset = -1;

    config.pin_xclk = 15;
    config.pin_sccb_sda = 4;
    config.pin_sccb_scl = 5;

    config.pin_d0 = 11;
    config.pin_d1 = 9;
    config.pin_d2 = 8;
    config.pin_d3 = 10;
    config.pin_d4 = 12;
    config.pin_d5 = 18;
    config.pin_d6 = 17;
    config.pin_d7 = 16;

    config.pin_vsync = 6;
    config.pin_href = 7;
    config.pin_pclk = 13;

    config.xclk_freq_hz = 20000000;
    config.ledc_timer = LEDC_TIMER_0;
    config.ledc_channel = LEDC_CHANNEL_0;

    config.pixel_format = PIXFORMAT_JPEG;
    config.frame_size = FRAMESIZE_QVGA;  // 320 x 240
    config.jpeg_quality = 15;
    config.fb_count = 1;

    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;

    ESP_LOGI(CAM_TAG, "Initializing OV3660...");

    int64_t start_us = esp_timer_get_time();

    esp_err_t err = esp_camera_init(&config);

    int64_t elapsed_us = esp_timer_get_time() - start_us;

    ESP_LOGI(CAM_TAG, "Camera init time: %.1f ms",
             elapsed_us / 1000.0);

    if (err != ESP_OK) {
        ESP_LOGE(CAM_TAG, "Camera init failed: %s",
                esp_err_to_name(err));

        xSemaphoreGive(camera_mutex);
        return err;
    }

    camera_mode = 0;
    camera_stop_requested.store(false);
    camera_ready = true;

    camera_led_set(true);

    ESP_LOGI(CAM_TAG, "Camera initialized successfully");

    // Release camera access after initialization
    xSemaphoreGive(camera_mutex);

    return ESP_OK;
}

// Return one JPEG image to an HTTP client

static esp_err_t camera_capture_handler(httpd_req_t *req)
{
    if (camera_mutex == nullptr) {
        httpd_resp_set_status(req, "503 Service Unavailable");
        return httpd_resp_sendstr(req, "Camera not ready");
    }

    // Wait for exclusive camera access
    if (xSemaphoreTake(camera_mutex, pdMS_TO_TICKS(2000)) != pdTRUE) {
        httpd_resp_set_status(req, "503 Service Unavailable");
        return httpd_resp_sendstr(req, "Camera is busy");
    }

    // Check camera status while holding the mutex
    if (!camera_ready) {
        xSemaphoreGive(camera_mutex);

        httpd_resp_set_status(req, "503 Service Unavailable");
        return httpd_resp_sendstr(req, "Camera is not initialized");
    }

    camera_fb_t *fb = esp_camera_fb_get();

    if (fb == nullptr) {
        ESP_LOGE(CAM_TAG, "Capture failed");

        xSemaphoreGive(camera_mutex);

        httpd_resp_set_status(req, "500 Internal Server Error");
        return httpd_resp_sendstr(req, "Capture failed");
    }

    ESP_LOGI(CAM_TAG, "Captured JPEG: %u bytes",
             (unsigned)fb->len);

    httpd_resp_set_type(req, "image/jpeg");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");

    esp_err_t result = httpd_resp_send(
        req,
        reinterpret_cast<const char *>(fb->buf),
        fb->len
    );

    esp_camera_fb_return(fb);

    // Allow NEXT_MODE to change the sensor effect
    xSemaphoreGive(camera_mutex);

    return result;
}




static void camera_next_mode()
{
    if (camera_mutex == nullptr) {
        ESP_LOGW(CAM_TAG, "Camera is not ready");
        return;
    }

    if (xSemaphoreTake(camera_mutex, pdMS_TO_TICKS(2000)) != pdTRUE) {
        ESP_LOGW(CAM_TAG, "Camera is busy");
        return;
    }

    // Check camera state while holding the mutex
    if (!camera_ready) {
        ESP_LOGW(CAM_TAG, "Camera is not initialized");
        xSemaphoreGive(camera_mutex);
        return;
    }

    sensor_t *sensor = esp_camera_sensor_get();

    if (sensor != nullptr) {
        int next = (camera_mode + 1) % 4;

        int result = sensor->set_special_effect(
            sensor, camera_effects[next]
        );

        if (result == 0) {
            camera_mode = next;
            ESP_LOGI(CAM_TAG, "Mode: %s",
                     camera_mode_names[camera_mode]);
        } else {
            ESP_LOGE(CAM_TAG, "Mode switch failed");
        }
    }

    xSemaphoreGive(camera_mutex);
}


// Return current mode to the iPhone



static esp_err_t camera_status_handler(httpd_req_t *req)
{
    bool ready = false;
    int mode = 0;

    if (camera_mutex != nullptr) {

        // Avoid reporting OFF when the camera is only busy
        if (xSemaphoreTake(
                camera_mutex,
                pdMS_TO_TICKS(200)) != pdTRUE) {

            httpd_resp_set_status(
                req,
                "503 Service Unavailable"
            );

            httpd_resp_set_type(req, "text/plain");

            return httpd_resp_sendstr(
                req,
                "Camera status busy"
            );
        }

        ready = camera_ready;
        mode = camera_mode;

        xSemaphoreGive(camera_mutex);
    }

    // Return camera state and latest photo version
    char json[192];

    snprintf(
        json,
        sizeof(json),
        "{\"camera\":%s,\"mode\":\"%s\","
        "\"photo_version\":%lu,\"countdown\":%d}",
        ready ? "true" : "false",
        camera_mode_names[mode],
        (unsigned long)photo_version.load(),
        camera_countdown.load()
    );

    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");

    return httpd_resp_sendstr(req, json);
}





static esp_err_t camera_stream_handler(httpd_req_t *req)
{
    if (camera_mutex == nullptr) {
        httpd_resp_set_status(req, "503 Service Unavailable");
        return httpd_resp_sendstr(req, "Camera not ready");
    }

    httpd_resp_set_type(
        req,
        "multipart/x-mixed-replace;boundary=frame"
    );

    httpd_resp_set_hdr(
        req,
        "Cache-Control",
        "no-store"
    );

    ESP_LOGI(CAM_TAG, "MJPEG stream started");

    while (true) {
        // Protect camera access during frame handling
        if (xSemaphoreTake(
                camera_mutex,
                pdMS_TO_TICKS(2000)
            ) != pdTRUE) {
            ESP_LOGW(CAM_TAG, "Stream waiting for camera");
            continue;
        }

        if (!camera_ready || camera_stop_requested.load()) {
            xSemaphoreGive(camera_mutex);
            break;
        }

        camera_fb_t *fb = esp_camera_fb_get();

        if (fb == nullptr) {
            xSemaphoreGive(camera_mutex);
            ESP_LOGW(CAM_TAG, "Stream frame unavailable");
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }

        char header[128];

        int header_len = snprintf(
            header,
            sizeof(header),
            "\r\n--frame\r\n"
            "Content-Type: image/jpeg\r\n"
            "Content-Length: %u\r\n\r\n",
            (unsigned)fb->len
        );

        esp_err_t result = ESP_FAIL;

        if (header_len > 0 &&
            header_len < (int)sizeof(header)) {

            result = httpd_resp_send_chunk(
                req,
                header,
                header_len
            );

            if (result == ESP_OK) {
                result = httpd_resp_send_chunk(
                    req,
                    reinterpret_cast<const char *>(fb->buf),
                    fb->len
                );
            }
        }

        esp_camera_fb_return(fb);
        xSemaphoreGive(camera_mutex);

        if (result != ESP_OK) {
            break;
        }

        // Limit preview load while ESP-SR is running
        vTaskDelay(pdMS_TO_TICKS(50));
    }

    ESP_LOGI(CAM_TAG, "MJPEG stream stopped");
    return ESP_OK;
}



static esp_err_t camera_test_stop()
{
    if (camera_mutex == nullptr) {
        return ESP_OK;
    }

    // Request the MJPEG stream to stop
    camera_stop_requested.store(true);

    // Wait until current camera access is finished
    if (xSemaphoreTake(
            camera_mutex,
            pdMS_TO_TICKS(5000)) != pdTRUE) {

        ESP_LOGW(CAM_TAG, "Camera busy, cannot close");

        // Camera remains active, so cancel the stop request
        camera_stop_requested.store(false);

        return ESP_ERR_TIMEOUT;
    }

    if (!camera_ready) {
        xSemaphoreGive(camera_mutex);
        return ESP_OK;
    }

    ESP_LOGI(CAM_TAG, "Closing camera...");

    esp_err_t err = esp_camera_deinit();

    if (err == ESP_OK) {
        camera_ready = false;
        camera_mode = 0;

        // Turn off the indicator LED
        camera_led_set(false);

        ESP_LOGI(CAM_TAG, "Camera closed successfully");

    } else {
        ESP_LOGE(CAM_TAG, "Camera close failed: %s",
                 esp_err_to_name(err));

        // Camera may still be active
        camera_stop_requested.store(false);
    }

    xSemaphoreGive(camera_mutex);

    return err;
}


static esp_err_t camera_take_picture()
{
    if (camera_mutex == nullptr || photo_mutex == nullptr) {
        ESP_LOGW(CAM_TAG, "Camera or photo storage not ready");
        return ESP_ERR_INVALID_STATE;
    }

    // Check camera state before starting countdown
    if (xSemaphoreTake(camera_mutex, pdMS_TO_TICKS(2000)) != pdTRUE) {
        return ESP_ERR_TIMEOUT;
    }

    bool ready = camera_ready && !camera_stop_requested.load();
    xSemaphoreGive(camera_mutex);

    if (!ready) {
        ESP_LOGW(CAM_TAG, "Cannot take picture: camera OFF");
        return ESP_ERR_INVALID_STATE;
    }

    // Reserve the yellow LED for photo countdown
    xSemaphoreTake(indicator_mutex, portMAX_DELAY);
    // Three-second countdown
    for (int seconds = 3; seconds > 0; --seconds) {

        // Publish countdown state to HTTP server
        camera_countdown.store(seconds);

        ESP_LOGI(CAM_TAG, "Taking picture in %d...", seconds);

        // Blink only the countdown LED
        // Red LED stays OFF during countdown
        ESP_ERROR_CHECK(gpio_set_level(CAMERA_COUNTDOWN_LED_PIN, 1));
        vTaskDelay(pdMS_TO_TICKS(200));

        ESP_ERROR_CHECK(gpio_set_level(CAMERA_COUNTDOWN_LED_PIN, 0));
        vTaskDelay(pdMS_TO_TICKS(800));
    }
    // Countdown finished
    camera_countdown.store(0);
    xSemaphoreGive(indicator_mutex);

    // Capture after the countdown
    if (xSemaphoreTake(camera_mutex, pdMS_TO_TICKS(5000)) != pdTRUE) {
        ESP_LOGW(CAM_TAG, "Camera busy during photo capture");
        return ESP_ERR_TIMEOUT;
    }

    if (!camera_ready || camera_stop_requested.load()) {
        xSemaphoreGive(camera_mutex);
        return ESP_ERR_INVALID_STATE;
    }

    camera_fb_t *fb = esp_camera_fb_get();

    if (fb == nullptr) {
        xSemaphoreGive(camera_mutex);
        ESP_LOGE(CAM_TAG, "Photo capture failed");
        return ESP_FAIL;
    }

    // Copy JPEG into independent PSRAM storage
    size_t new_size = fb->len;

    uint8_t *new_photo = static_cast<uint8_t *>(
        heap_caps_malloc(
            new_size,
            MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
        )
    );

    if (new_photo == nullptr) {
        esp_camera_fb_return(fb);
        xSemaphoreGive(camera_mutex);

        ESP_LOGE(CAM_TAG, "Photo PSRAM allocation failed");
        return ESP_ERR_NO_MEM;
    }

    memcpy(new_photo, fb->buf, new_size);

    esp_camera_fb_return(fb);
    xSemaphoreGive(camera_mutex);

    // Replace the previous saved photo
    xSemaphoreTake(photo_mutex, portMAX_DELAY);

    uint8_t *old_photo = latest_photo;
    latest_photo = new_photo;
    latest_photo_size = new_size;

    uint32_t version = photo_version.fetch_add(1) + 1;

    xSemaphoreGive(photo_mutex);

    if (old_photo != nullptr) {
        heap_caps_free(old_photo);
    }

    ESP_LOGI(CAM_TAG,
             "Photo saved: %u bytes, version=%lu",
             (unsigned)new_size,
             (unsigned long)version);

    // Photo successfully captured: yellow LED ON for 500 ms
    if (xSemaphoreTake(indicator_mutex, portMAX_DELAY) == pdTRUE) {

        ESP_ERROR_CHECK(gpio_set_level(CAMERA_COUNTDOWN_LED_PIN, 1));

        vTaskDelay(pdMS_TO_TICKS(500));

        ESP_ERROR_CHECK(gpio_set_level(CAMERA_COUNTDOWN_LED_PIN, 0));

        xSemaphoreGive(indicator_mutex);
    }

    return ESP_OK;
}


static esp_err_t camera_photo_handler(httpd_req_t *req)
{
    if (photo_mutex == nullptr) {
        httpd_resp_set_status(req, "503 Service Unavailable");
        return httpd_resp_sendstr(req, "Photo storage unavailable");
    }

    if (xSemaphoreTake(photo_mutex, pdMS_TO_TICKS(5000)) != pdTRUE) {
        httpd_resp_set_status(req, "503 Service Unavailable");
        return httpd_resp_sendstr(req, "Photo storage busy");
    }

    if (latest_photo == nullptr || latest_photo_size == 0) {
        xSemaphoreGive(photo_mutex);

        httpd_resp_set_status(req, "404 Not Found");
        return httpd_resp_sendstr(req, "No photo captured yet");
    }

    httpd_resp_set_type(req, "image/jpeg");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");

    // Keep the photo buffer protected while HTTP sends it
    esp_err_t result = httpd_resp_send(
        req,
        reinterpret_cast<const char *>(latest_photo),
        latest_photo_size
    );

    xSemaphoreGive(photo_mutex);

    return result;
}
