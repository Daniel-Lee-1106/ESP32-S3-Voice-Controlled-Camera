#pragma once

#include <cstring>

#include "esp_err.h"
#include "esp_log.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "esp_http_server.h"
#include "nvs_flash.h"
#include "camera_control.h"
static const char *WIFI_TAG = "WIFI_TEST";

static const char *WIFI_SSID = "ESP32-Voice-Camera"; // set your WiFi name
static const char *WIFI_PASSWORD = "VoiceCam2026"; // set your WiFi password

// Web page returned to the iPhone

static esp_err_t wifi_home_handler(httpd_req_t *req)
{
    const char *html = R"HTML(
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport"
          content="width=device-width, initial-scale=1">

    <title>ESP32-S3 Camera</title>

    <style>
        body {
            font-family: Arial, sans-serif;
            text-align: center;
            background: #101827;
            color: white;
            margin: 0;
            padding: 20px;
        }

        .card {
            max-width: 600px;
            margin: 20px auto;
            padding: 20px;
            background: #1e293b;
            border-radius: 16px;
        }

        h1 {
            color: #4ade80;
        }

        #preview {
            width: 100%;
            border-radius: 12px;
            background: #111827;
        }

        #mode {
            color: #4ade80;
            font-weight: bold;
        }

        .hint {
            color: #94a3b8;
            font-size: 14px;
        }

        .preview-container {
            position: relative;
        }

        #countdown {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);

            font-size: 100px;
            font-weight: bold;
            color: white;
            text-shadow: 0 0 15px black;

            display: none;
            pointer-events: none;
        }

        #flash {
            position: absolute;
            inset: 0;
            background: white;
            border-radius: 12px;
            opacity: 0;
            pointer-events: none;
            z-index: 10;
        }

        #flash.active {
            animation: shutterFlash 150ms ease-out;
        }

        @keyframes shutterFlash {
            from {
                opacity: 1;
            }
            to {
                opacity: 0;
            }
        }
    </style>
</head>

<body>
    <div class="card">
        <h1>ESP32-S3 Camera</h1>

        <h3>Current Mode: <span id="mode">Loading...</span></h3>

        <div class="preview-container">
            <img id="preview" alt="Camera Preview">
            <div id="countdown"></div>
            <div id="flash"></div>
        </div>
        <h3>Last Captured Photo</h3>

        <img
            id="lastPhoto"
            alt="Last captured photo"
            style="width:100%;display:none;border-radius:12px;"
        >

        <p>
            <a
                id="savePhoto"
                href="/photo"
                download="latest_photo.jpg"
                style="display:none;color:#4ade80;"
            >
                Save Photo
            </a>
        </p>
        <p class="hint">Voice-controlled MJPEG Camera</p>
        <p class="hint">Say "Hi ESP", then "Next mode".</p>
    </div>



<script>
    const preview = document.getElementById('preview');
    const modeLabel = document.getElementById('mode');

    const lastPhoto = document.getElementById('lastPhoto');
    const savePhoto = document.getElementById('savePhoto');

    let lastPhotoVersion = 0;
    let lastFlashVersion = null;

    function triggerFlash() {
        const flash = document.getElementById('flash');

        flash.classList.remove('active');

        // Restart the CSS animation
        void flash.offsetWidth;

        flash.classList.add('active');
    }
    const streamUrl =
        'http://' + location.hostname + ':81/stream';

    let cameraWasOn = false;
    let streamRequested = false;
    let statusBusy = false;
    let nextRetryAt = 0;

    // Avoid creating multiple MJPEG connections
    function startStream() {
        if (streamRequested || !cameraWasOn) {
            return;
        }

        if (Date.now() < nextRetryAt) {
            return;
        }

        streamRequested = true;

        console.log('Connecting to MJPEG stream');

        preview.src = streamUrl + '?t=' + Date.now();
    }

    // Remove the old MJPEG image source
    function stopStream() {
        streamRequested = false;

        preview.removeAttribute('src');

        console.log('MJPEG preview stopped');
    }

    // Retry only after a cooldown period
    preview.onerror = () => {
        if (!cameraWasOn) {
            return;
        }

        console.log('MJPEG connection failed');

        nextRetryAt = Date.now() + 5000;

        stopStream();
    };

    async function updateMode() {
        // Do not overlap HTTP status requests
        if (statusBusy) {
            return;
        }

        statusBusy = true;

        try {
            const response = await fetch('/status', {
                cache: 'no-store'
            });

            if (!response.ok) {
                throw new Error('Status unavailable');
            }

            const data = await response.json();

            const countdownLabel =
                document.getElementById('countdown');

            if (data.camera && data.countdown > 0) {
                countdownLabel.textContent = data.countdown;
                countdownLabel.style.display = 'block';
            } else {
                countdownLabel.style.display = 'none';
            }

            // Trigger flash only when a new photo is captured
            if (lastFlashVersion !== null &&
                data.photo_version > lastFlashVersion) {

                triggerFlash();
            }

            lastFlashVersion = data.photo_version;

            // Display a newly captured photo
            if (data.photo_version > 0 &&
                data.photo_version !== lastPhotoVersion) {

                lastPhotoVersion = data.photo_version;


                const photoUrl =
                    '/photo?v=' + data.photo_version;

                lastPhoto.onload = () => {
                    lastPhoto.style.display = 'block';

                    savePhoto.href = photoUrl;
                    savePhoto.style.display = 'inline-block';

                    console.log('Photo loaded successfully');
                };

                lastPhoto.onerror = () => {
                    console.log('Failed to load captured photo');

                    // Allow a retry on the next status update
                    lastPhotoVersion = 0;

                    lastPhoto.style.display = 'none';
                    savePhoto.style.display = 'none';
                };

                lastPhoto.src = photoUrl;
            }
            
            if (data.camera === true) {
                modeLabel.textContent = data.mode;

                // Camera changed from OFF to ON
                if (!cameraWasOn) {
                    cameraWasOn = true;
                    nextRetryAt = 0;

                    console.log('Camera is ON');
                }

                startStream();

            } else {
                modeLabel.textContent = 'CAMERA OFF';

                // Camera changed from ON to OFF
                if (cameraWasOn || streamRequested) {
                    cameraWasOn = false;
                    stopStream();
                }
            }

        } catch (error) {
            console.log('Status polling failed:', error);
            // Keep the previous state on a temporary error
        } finally {
            statusBusy = false;
        }
    }

    updateMode();
    setInterval(updateMode, 200);
</script>

</body>
</html>
)HTML";

    httpd_resp_set_type(req, "text/html; charset=utf-8");

    return httpd_resp_send(
        req,
        html,
        HTTPD_RESP_USE_STRLEN
    );
}


// Log when a phone connects or disconnects
static void wifi_event_handler(
    void *arg,
    esp_event_base_t event_base,
    int32_t event_id,
    void *event_data)
{
    if (event_base != WIFI_EVENT) {
        return;
    }

    if (event_id == WIFI_EVENT_AP_STACONNECTED) {
        ESP_LOGI(WIFI_TAG, "A device connected to Wi-Fi");
    } else if (event_id == WIFI_EVENT_AP_STADISCONNECTED) {
        ESP_LOGI(WIFI_TAG, "A device disconnected from Wi-Fi");
    }
}

static void wifi_test_start()
{
    // Initialize NVS storage required by Wi-Fi
    esp_err_t ret = nvs_flash_init();

    if (ret == ESP_ERR_NVS_NO_FREE_PAGES ||
        ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }

    ESP_ERROR_CHECK(ret);

    // Initialize TCP/IP and Wi-Fi
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    esp_netif_t *ap_netif =
        esp_netif_create_default_wifi_ap();

    wifi_init_config_t init_config =
        WIFI_INIT_CONFIG_DEFAULT();

    ESP_ERROR_CHECK(esp_wifi_init(&init_config));

    ESP_ERROR_CHECK(esp_event_handler_register(
        WIFI_EVENT,
        ESP_EVENT_ANY_ID,
        &wifi_event_handler,
        nullptr
    ));

    wifi_config_t wifi_config = {};

    std::strncpy(
        reinterpret_cast<char *>(wifi_config.ap.ssid),
        WIFI_SSID,
        sizeof(wifi_config.ap.ssid) - 1
    );

    std::strncpy(
        reinterpret_cast<char *>(wifi_config.ap.password),
        WIFI_PASSWORD,
        sizeof(wifi_config.ap.password) - 1
    );

    wifi_config.ap.ssid_len = std::strlen(WIFI_SSID);
    wifi_config.ap.channel = 6;
    wifi_config.ap.max_connection = 2;
    wifi_config.ap.authmode = WIFI_AUTH_WPA2_PSK;

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));

    ESP_ERROR_CHECK(esp_wifi_set_config(
        WIFI_IF_AP,
        &wifi_config
    ));

    ESP_ERROR_CHECK(esp_wifi_start());

    // Read actual access point IP address
    esp_netif_ip_info_t ip_info = {};

    ESP_ERROR_CHECK(esp_netif_get_ip_info(
        ap_netif,
        &ip_info
    ));

    ESP_LOGI(WIFI_TAG, "Wi-Fi started");
    ESP_LOGI(WIFI_TAG, "SSID: %s", WIFI_SSID);
    ESP_LOGI(WIFI_TAG, "Password: %s", WIFI_PASSWORD);
    ESP_LOGI(
        WIFI_TAG,
        "Open Safari: http://" IPSTR,
        IP2STR(&ip_info.ip)
    );

    // Start the web server
    httpd_config_t http_config = HTTPD_DEFAULT_CONFIG();
    httpd_handle_t server = nullptr;

    ESP_ERROR_CHECK(httpd_start(
        &server,
        &http_config
    ));

    httpd_uri_t home_uri = {};
    home_uri.uri = "/";
    home_uri.method = HTTP_GET;
    home_uri.handler = wifi_home_handler;

    ESP_ERROR_CHECK(httpd_register_uri_handler(
        server,
        &home_uri
    ));

    // Register the JPEG capture URL
    httpd_uri_t capture_uri = {};
    capture_uri.uri = "/capture";
    capture_uri.method = HTTP_GET;
    capture_uri.handler = camera_capture_handler;

    httpd_uri_t status_uri = {};
    status_uri.uri = "/status";
    status_uri.method = HTTP_GET;
    status_uri.handler = camera_status_handler;

    ESP_ERROR_CHECK(httpd_register_uri_handler(
        server,
        &status_uri
    ));

    ESP_ERROR_CHECK(httpd_register_uri_handler(
        server,
        &capture_uri
    ));

    // Serve WakeNet-triggered raw microphone recordings for PC inference.
    httpd_uri_t command_status_uri = {};
    command_status_uri.uri = "/command/status";
    command_status_uri.method = HTTP_GET;
    command_status_uri.handler = command_audio_status_handler;
    ESP_ERROR_CHECK(httpd_register_uri_handler(server, &command_status_uri));

    httpd_uri_t command_wav_uri = {};
    command_wav_uri.uri = "/command.wav";
    command_wav_uri.method = HTTP_GET;
    command_wav_uri.handler = command_audio_wav_handler;
    ESP_ERROR_CHECK(httpd_register_uri_handler(server, &command_wav_uri));

    ESP_LOGI(WIFI_TAG, "HTTP server started");
    ESP_LOGI(WIFI_TAG, "Camera URL: http://192.168.4.1/capture");

    httpd_uri_t photo_uri = {};
    photo_uri.uri = "/photo";
    photo_uri.method = HTTP_GET;
    photo_uri.handler = camera_photo_handler;

    ESP_ERROR_CHECK(
        httpd_register_uri_handler(server, &photo_uri)
    );

    // Use a separate HTTP server for continuous MJPEG streaming
    httpd_handle_t stream_server = nullptr;

    httpd_config_t stream_config = HTTPD_DEFAULT_CONFIG();
    stream_config.server_port = 81;
    stream_config.ctrl_port = 32769;

    ESP_ERROR_CHECK(httpd_start(
        &stream_server,
        &stream_config
    ));

    httpd_uri_t stream_uri = {};
    stream_uri.uri = "/stream";
    stream_uri.method = HTTP_GET;
    stream_uri.handler = camera_stream_handler;

    ESP_ERROR_CHECK(httpd_register_uri_handler(
        stream_server,
        &stream_uri
    ));

    ESP_LOGI(WIFI_TAG, "Stream server started on port 81");

}
