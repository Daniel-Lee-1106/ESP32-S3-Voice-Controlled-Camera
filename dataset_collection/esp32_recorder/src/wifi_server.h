#pragma once

#include <cstring>

#include "esp_err.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "nvs_flash.h"

// dataset_record_handler() is defined by dataset_recorder.h,
// which must be included before this header in main.cpp.
static const char *WIFI_TAG = "DATASET_WIFI";
static const char *WIFI_SSID = "ESP32-Audio-Dataset"; // set your WiFi name
static const char *WIFI_PASSWORD = "AudioData2026"; // set your WiFi password

static esp_err_t wifi_home_handler(httpd_req_t *req)
{
    const char *html = R"HTML(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ESP32-S3 Audio Dataset Recorder</title>
<style>
body { font-family: Arial, sans-serif; max-width: 560px; margin: 60px auto;
       padding: 16px; background: #101827; color: #fff; text-align: center; }
.card { background: #1e293b; border-radius: 16px; padding: 24px; }
a { display: inline-block; padding: 16px 24px; background: #4ade80;
    color: #101827; border-radius: 10px; text-decoration: none; font-weight: bold; }
p { line-height: 1.6; color: #cbd5e1; }
</style>
</head>
<body>
<div class="card">
<h2>ESP32-S3 Audio Dataset Recorder</h2>
<p>Click the button, then speak one command.<br>
The LED stays ON during the 3-second recording.</p>
<p><a href="/record">Record 3 Seconds &amp; Download WAV</a></p>
<p>Audio format: 16 kHz / mono / 16-bit PCM</p>
<p>Rename each downloaded file with its speaker and command label.</p>
</div>
</body>
</html>
)HTML";
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    return httpd_resp_send(req, html, HTTPD_RESP_USE_STRLEN);
}

static void wifi_event_handler(void *arg, esp_event_base_t base,
                               int32_t event_id, void *event_data)
{
    if (base != WIFI_EVENT) return;
    if (event_id == WIFI_EVENT_AP_STACONNECTED) {
        ESP_LOGI(WIFI_TAG, "Client connected");
    } else if (event_id == WIFI_EVENT_AP_STADISCONNECTED) {
        ESP_LOGI(WIFI_TAG, "Client disconnected");
    }
}

static void wifi_test_start()
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES ||
        err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_t *ap_netif = esp_netif_create_default_wifi_ap();

    wifi_init_config_t init_config = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init_config));
    ESP_ERROR_CHECK(esp_event_handler_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, nullptr));

    wifi_config_t wifi_config = {};
    std::strncpy(reinterpret_cast<char *>(wifi_config.ap.ssid),
                 WIFI_SSID, sizeof(wifi_config.ap.ssid) - 1);
    std::strncpy(reinterpret_cast<char *>(wifi_config.ap.password),
                 WIFI_PASSWORD, sizeof(wifi_config.ap.password) - 1);
    wifi_config.ap.ssid_len = std::strlen(WIFI_SSID);
    wifi_config.ap.channel = 6;
    wifi_config.ap.max_connection = 2;
    wifi_config.ap.authmode = WIFI_AUTH_WPA2_PSK;

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());

    esp_netif_ip_info_t ip_info = {};
    ESP_ERROR_CHECK(esp_netif_get_ip_info(ap_netif, &ip_info));
    ESP_LOGI(WIFI_TAG, "SSID: %s", WIFI_SSID);
    ESP_LOGI(WIFI_TAG, "Password: %s", WIFI_PASSWORD);
    ESP_LOGI(WIFI_TAG, "Open http://" IPSTR, IP2STR(&ip_info.ip));

    httpd_config_t http_config = HTTPD_DEFAULT_CONFIG();
    httpd_handle_t server = nullptr;
    ESP_ERROR_CHECK(httpd_start(&server, &http_config));

    httpd_uri_t home_uri = {};
    home_uri.uri = "/";
    home_uri.method = HTTP_GET;
    home_uri.handler = wifi_home_handler;
    ESP_ERROR_CHECK(httpd_register_uri_handler(server, &home_uri));

    httpd_uri_t record_uri = {};
    record_uri.uri = "/record";
    record_uri.method = HTTP_GET;
    record_uri.handler = dataset_record_handler;
    ESP_ERROR_CHECK(httpd_register_uri_handler(server, &record_uri));

    ESP_LOGI(WIFI_TAG, "Audio recording HTTP server ready");
}
