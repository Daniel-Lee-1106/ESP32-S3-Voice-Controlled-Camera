idf_component_register(
    SRCS
        "main.cpp"
        "audio_features.cpp"
        "cnn_inference.cpp"
        "model_data.cpp"
    INCLUDE_DIRS "."
    REQUIRES
        driver
        esp_wifi
        esp_netif
        esp_event
        esp_http_server
        esp_timer
        nvs_flash
        esp32-camera
        esp-tflite-micro
)
