# ESP32-S3 Voice-Controlled Camera

A voice-controlled camera system built with **ESP32-S3, ESP-IDF, FreeRTOS, and Espressif ESP-SR**.

This project allows users to control an OV3660 camera using spoken English commands. In addition to the current speech recognition implementation, we are developing a **custom CNN-based speech command recognition model** trained using our own collected audio dataset.

## 1. Project Overview

The goal of this project is to develop an embedded voice-controlled camera that can recognize spoken commands and perform camera operations without requiring physical buttons.

The current implementation uses:

- **WakeNet9** for wake-word detection ("Hi ESP")
- **MultiNet6** for English speech command recognition (current implementation, self-train model for future implementation)
- **ESP32-S3** for embedded processing
- **OV3660** for image capture and streaming
- **INMP441** I²S microphone for audio input
- **FreeRTOS** for concurrent audio processing and camera control
- **Wi-Fi** for accessing camera functionality

### Custom CNN Development

We are also working on a custom CNN-based speech command recognition model using audio recordings collected from multiple speakers.

Our long-term goal is to replace MultiNet6 with our own trained and quantized CNN model while retaining WakeNet9 for wake-word detection.

**Current status:** The main firmware uses MultiNet6. The custom CNN model is under development and has not yet been integrated into the ESP32-S3 firmware.

## 2. Current Features

### Voice Commands

Say **"Hi ESP"** to activate voice recognition, followed by one of these commands:

| Voice Command | Action |
|---|---|
| OPEN CAMERA | Initialize and activate the camera |
| CLOSE CAMERA | Deinitialize the camera |
| NEXT MODE | Switch between camera image effects |
| TAKE A PICTURE | Capture and store a photo after a 3-second countdown |

### Camera Features

- OV3660 camera initialization and shutdown
- JPEG image capture
- Camera preview streaming over Wi-Fi
- Multiple image effects
- Photo storage using PSRAM
- Camera status indication using LEDs

### LED Indicators

The intended camera status LED behavior is:

| Camera Status | Green LED | Red LED |
|---|---|---|
| Camera OFF | OFF | ON |
| Camera ON | ON | OFF |
| Taking a picture | Blinking | OFF |

**Note:** The dual-LED configuration should be verified on the final hardware before use.

## 3. Hardware Requirements

- Freenove ESP32-S3 WROOM development board (8 MB Flash / 8 MB PSRAM)
- OV3660 camera module
- INMP441 I²S microphone
- Green LED and red LED
- Current-limiting resistors (e.g., 330 Ω)
- Jumper wires
- USB cable

### Microphone Connections

| INMP441 | ESP32-S3 |
|---|---|
| SCK / BCLK | GPIO41 |
| WS / LRCLK | GPIO42 |
| SD | GPIO39 |
| L/R | GND |
| VDD | 3.3V |
| GND | GND |

### LED Connections

| Component | GPIO |
|---|---|
| Green LED | GPIO21 |
| Red LED | GPIO2 (proposed; verify before use) |

The OV3660 camera uses additional GPIO pins configured in `src/camera_test.h`.

## 4. Software Requirements

The main firmware and the audio recorder firmware are developed using **Visual Studio Code with the PlatformIO IDE extension**.

Recommended development environment:

- Visual Studio Code
- PlatformIO IDE extension
- ESP-IDF framework (current development version: 5.5.3)
- Git
- Python 3 for dataset collection

PlatformIO manages the embedded build environment and project dependencies.

## 5. Repository Structure

    ESP32-S3-Voice-Controlled-Camera/
    │
    ├── platformio.ini
    ├── partitions.csv
    ├── sdkconfig.defaults
    ├── src/
    │   ├── main.cpp
    │   ├── camera_test.h
    │   ├── wifi_test.h
    │   ├── CMakeLists.txt
    │   └── idf_component.yml
    │
    ├── dataset_collection/
    │   ├── collect_data.py
    │   │
    │   └── esp32_recorder/
    │       ├── platformio.ini
    │       ├── src/
    │       └── ...
    │
    ├── .gitignore
    └── README.md

### Main Firmware

The Repository root contains the main voice-controlled camera firmware.

Important files:

- `src/main.cpp` — Microphone input, WakeNet/MultiNet recognition, FreeRTOS tasks, and camera command handling
- `src/camera_test.h` — Camera initialization, image effects, photo capture, and LED control
- `src/wifi_test.h` — Wi-Fi and related camera access functionality
- `platformio.ini` — PlatformIO project configuration
- `partitions.csv` — Flash partition configuration
- `src/idf_component.yml` — ESP-IDF component dependencies

### Dataset Collection

The `dataset_collection/` directory contains a separate system for collecting voice recordings for custom speech recognition model development.

- `esp32_recorder/` — Independent ESP32-S3 firmware for recording WAV audio
- `collect_data.py` — Python script for downloading and organizing recorded audio samples

**Important:** The main firmware and the audio recorder are separate PlatformIO projects. They must be built and uploaded separately.

## 6. How to Build and Run the Main Firmware

### Step 1: Install Development Tools

1. Install Visual Studio Code.
2. Install the **PlatformIO IDE** extension.
3. Install Git.

### Step 2: Clone the Repository

Clone this GitHub Repository to your local computer.

### Step 3: Open the Main Project

In VS Code:

1. Select **File → Open Folder**.
2. Open the root folder `ESP32-S3-Voice-Controlled-Camera`.
3. Wait for PlatformIO and ESP-IDF dependencies to finish setting up.

The root folder contains the `platformio.ini` for the main firmware.

### Step 4: Build the Firmware

Open the PlatformIO project tasks and select **Build**.

Alternatively, run `pio run` from the project root if the PlatformIO CLI is available.

### Step 5: Upload to ESP32-S3

1. Connect the ESP32-S3 board using USB.
2. Select the appropriate serial port if required.
3. Select **Upload** in PlatformIO.
4. Open **Serial Monitor** to view logs.

### Step 6: Test Voice Commands

After the device initializes:

1. Say **"Hi ESP"**.
2. Wait for the device to enter command recognition mode.
3. Say **"OPEN CAMERA"**.
4. Try the other supported voice commands.

Wi-Fi configuration may need to be adjusted for your network before uploading.

## 7. How to Use the Audio Dataset Recorder

The dataset recorder is a separate firmware project and is **not** part of the main camera firmware build.

### Step 1: Open the Recorder Project

In VS Code, select **File → Open Folder** and open:

`dataset_collection/esp32_recorder/`

Do not open the Repository root when building the recorder firmware.

### Step 2: Build and Upload

Use PlatformIO **Build** and **Upload** to flash the recorder firmware to the ESP32-S3.

Uploading this firmware replaces the currently installed main camera firmware on the board.

### Step 3: Connect to the ESP32 Wi-Fi

The recorder creates a Wi-Fi access point:

**SSID:** `ESP32-Audio-Dataset`

Connect your computer to this access point.

### Step 4: Record Audio

The recorder provides an HTTP endpoint:

`http://192.168.4.1/record`

Each request records approximately 3 seconds of audio and returns a WAV file.

Audio format:

- Sample rate: 16 kHz
- Channels: Mono
- Bit depth: 16-bit PCM
- File format: WAV

### Step 5: Collect Audio Using Python

The `dataset_collection/collect_data.py` script is used to request recordings and organize them into labeled directories.

The dataset categories are:

- `open_camera`
- `close_camera`
- `next_mode`
- `take_picture`
- `unknown`
- `silence`

Refer to the script's configuration and command-line options before running it.

**Privacy note:** Recorded voices should not be uploaded to a public Repository without the speakers' consent. Raw WAV recordings are excluded by the Git ignore rules.

## 8. System Architecture

### Current Speech Recognition Pipeline

1. INMP441 microphone captures audio through I²S.
2. WakeNet9 detects the wake phrase "Hi ESP".
3. MultiNet6 recognizes one of the supported commands.
4. The recognized command is sent to a FreeRTOS queue.
5. A dedicated camera control task executes the requested operation.
6. The camera status and LED indicators are updated.

This separation allows speech recognition and camera operations to run in different FreeRTOS tasks.

### Planned Speech Recognition Pipeline

The planned architecture retains the wake-word detection stage but replaces MultiNet6 with a custom CNN model:

**INMP441 → WakeNet9 → Custom CNN Speech Recognition → FreeRTOS Camera Command Queue → Camera Control**

The CNN-based recognition stage is under development and is not yet included in the current firmware.

## 9. Custom CNN Development Roadmap

The custom speech recognition work includes the following stages:

1. Collect speech recordings from multiple speakers.
2. Organize recordings into command categories.
3. Prepare speaker-independent training, validation, and test sets.
4. Train and evaluate a custom CNN speech recognition model.
5. Apply INT8 quantization for efficient embedded inference.
6. Integrate the model using TensorFlow Lite Micro or another suitable embedded inference runtime.
7. Evaluate recognition accuracy, memory usage, and inference performance on the ESP32-S3.
8. Replace MultiNet6 while retaining WakeNet9.

The dataset recording firmware and Python collection script support this development process.

## 10. Notes for Contributors

- Use the correct `platformio.ini` for the firmware you want to build.
- Do not commit generated `.pio/` or `build/` directories.
- Do not commit personal Wi-Fi credentials or API keys.
- Do not upload private audio recordings without permission.
- Test firmware changes on the ESP32-S3 before merging them into the main branch.
- Keep the main firmware and dataset recorder configurations separate.
- Clearly distinguish experimental CNN development from features already integrated into the main firmware.

## 11. Project Status

**Current implementation:** Voice-controlled camera prototype using WakeNet9 and MultiNet6, with separate audio dataset collection tools.

**Ongoing development:** Custom CNN-based speech command recognition model trained on our own audio dataset.

**Long-term goal:** Deploy the custom quantized CNN model on the ESP32-S3 to replace MultiNet6.

The project is under active development, and its implementation may change as the custom model progresses.
