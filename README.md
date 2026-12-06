# ESP32-S3 Voice-Controlled Camera

A voice-controlled camera with an **on-device, INT8-quantized convolutional neural network (CNN)** for speech command recognition, built using ESP32-S3, ESP-IDF, FreeRTOS, ESP-SR, and TensorFlow Lite Micro.

The system combines Espressif's WakeNet9 wake-word detector with a custom CNN trained on our own collected speech dataset. Speech command recognition runs locally on the ESP32-S3 without requiring cloud inference. Users can view the camera stream, switch image effects, and capture photos through a Wi-Fi-connected browser interface.

## 1. Features

- Wake-word activation using **"Hi ESP"**
- Custom **V6.2 INT8 CNN** for local speech command recognition
- Voice activity detection (VAD) and confidence-based command rejection
- Four voice-controlled camera commands
- OV3660 JPEG capture and MJPEG live streaming over Wi-Fi
- Four image effects: Color, Grayscale, Negative, and Sepia
- Three-second photo countdown with synchronized browser feedback and yellow LED blinking
- White screen flash and a brief steady yellow LED after photo capture
- Separate audio dataset collection firmware and Python collection tools

### Voice Commands

Say **"Hi ESP"**, wait for the wake-up indication, and then speak a command.

| Voice command | Model label | Action |
|---|---|---|
| Open camera | `open_camera` | Initialize and activate the camera |
| Close camera | `close_camera` | Deinitialize the camera |
| Next mode | `next_mode` | Cycle through the four image effects |
| Take a picture | `take_picture` | Capture a photo after a three-second countdown |

### LED Indicators

| Event | Indicator |
|---|---|
| Camera off | Red LED on |
| Camera on | Green LED on |
| Wake word detected | Brief yellow LED blinking |
| Photo countdown | Yellow LED blinks during the countdown |
| Photo captured | Yellow LED briefly stays on; browser displays a white flash |

Photos are held in PSRAM for access through the browser; this is not persistent storage across resets.

## 2. System Architecture

```mermaid
flowchart TD
    A["INMP441 microphone (I²S)"] --> B["WakeNet9 / ESP-SR"]
    B --> C{"Hi ESP detected?"}
    C -->|No| B
    C -->|Yes| D["Record 3 seconds of PCM audio"]
    D --> E["Signal preprocessing"]
    E --> F["INT8 CNN / TensorFlow Lite Micro"]
    F --> G{"VAD and confidence gate"}
    G -->|Reject| B
    G -->|Accept| H["FreeRTOS command queue"]
    H --> I["Camera control task"]
    H --> B
    I --> J["OV3660 / LEDs"]
    J --> K["Wi-Fi browser interface"]
```

WakeNet9 acts as an initial gate: the command CNN runs only after the wake word is detected. This avoids unnecessary CNN computation during idle periods and reduces the likelihood that unrelated speech or background noise will trigger camera actions. The microphone and wake-word detector remain active while waiting for the wake word.

The CNN and camera control run in separate FreeRTOS tasks. A queue forwards accepted commands to the camera control task.

### Signal Preprocessing

The embedded preprocessing pipeline converts a three-second audio recording into the feature representation expected by the CNN.

| Stage | Configuration |
|---|---|
| Audio input | 16 kHz, mono, 16-bit PCM; 48,000 samples |
| VAD | RMS energy, fourth-order 150 Hz high-pass filter, adaptive threshold |
| Speech alignment | 150 ms pre-roll; segment placed at 200 ms in the aligned input |
| Window | Hann, 512 samples |
| FFT | 512 points |
| Frame hop | 256 samples |
| Mel filterbank | 40 Mel bands |
| Feature representation | 186 × 40 normalized log-Mel spectrogram |
| CNN input | Quantized to INT8 using the model input scale and zero point |

The high-pass filter is used for VAD; the log-Mel feature extraction uses the aligned PCM samples. If VAD fails to detect speech, the original alignment is retained and the VAD gate can reject the resulting prediction.

### Non-command Rejection

The CNN has five output classes: the four camera commands and `silence`. Wake-word detection, VAD, and confidence/margin checks help reject unintended input rather than executing every CNN prediction. A command is executed only if its top score is at least **0.45** and exceeds the second-highest score by at least **0.12**; these thresholds are defined in `src/main.cpp`.

The `unknown` category is collected as part of the dataset, but is not a separate output class in the deployed five-class CNN. These gates reduce unintended activation but do not guarantee rejection of all unknown speech or noise.

## 3. Firmware Design

### FreeRTOS Tasks

The firmware separates audio streaming, wake-word detection, CNN inference, and camera control into dedicated FreeRTOS tasks. Real-time audio work runs at the highest priority so that microphone samples are never dropped while inference or camera operations are in progress.

| Task | Core | Priority | Stack | Responsibility |
|---|---|---:|---:|---|
| `audio_feed` | 0 | 5 | 8 KB | Reads 32-bit I²S samples, converts them to 16-bit PCM, feeds ESP-SR AFE, and fills the command recording buffer |
| `voice_detect` | 1 | 5 | 12 KB | Fetches AFE results, detects "Hi ESP", and requests a three-second command recording |
| `cnn_inference` | 1 | 3 | 16 KB | Runs feature extraction and INT8 CNN inference, then applies the confidence gate |
| `camera_control` | Any | 4 | 6 KB | Executes queued camera commands (open, close, next mode, take picture) |

The ESP-IDF HTTP server runs in its own task and serves the browser interface, MJPEG stream, and photo download.

### Command Flow and Synchronization

1. `voice_detect` detects the wake word, **disables WakeNet**, and requests a recording.
2. `audio_feed` copies the next 48,000 PCM samples into a capture buffer. When the buffer is full, it is swapped with a published buffer under a mutex (double buffering), so the audio path never waits for the consumer.
3. `voice_detect` observes the new recording version and wakes `cnn_inference` with a **task notification**.
4. `cnn_inference` copies the published buffer, runs the model, and sends an accepted command to a **five-entry FreeRTOS queue**. Camera operations are never executed inside the inference task.
5. After inference finishes, WakeNet is re-enabled. This prevents a second wake event from starting a new recording while the previous command is still being processed.

Shared resources are protected by separate mutexes:

| Mutex | Protects |
|---|---|
| Command audio mutex | Swapping and copying the published PCM recording |
| Camera mutex | Camera driver access shared by voice commands, MJPEG streaming, and capture requests |
| Photo mutex | The latest captured JPEG held in PSRAM |
| Indicator mutex | The yellow LED shared by wake-up feedback and the photo countdown |

Mutex waits use timeouts in the camera and streaming paths, so a stalled operation does not block other tasks indefinitely.

### Memory Layout

The ESP32-S3's 8 MB PSRAM holds the large buffers, keeping internal SRAM available for task stacks, Wi-Fi, and the ESP-SR runtime.

| Allocation | Location | Size |
|---|---|---:|
| Command audio buffers (capture + published) | PSRAM | 2 × 96 KB |
| CNN inference snapshot | PSRAM | 96 KB |
| TensorFlow Lite Micro tensor arena | PSRAM, 16-byte aligned | 1 MB (reserved) |
| Feature buffer (186 × 40 log-Mel) | PSRAM | ~29 KB |
| Camera frame buffer (QVGA JPEG, single buffer) | PSRAM | Driver-managed |
| Latest captured photo | PSRAM | Size of one JPEG |
| INT8 CNN model | Flash (application image, `model_data.cpp`) | 99.27 KiB |

Flash partitions (`partitions.csv`):

| Partition | Size | Contents |
|---|---:|---|
| `factory` (app) | 2 MB | Firmware, including the embedded CNN model |
| `model` (SPIFFS) | 5 MB | ESP-SR WakeNet9 model files |

## 4. Custom CNN Training and Deployment

The speech command model was trained on a custom audio dataset collected from multiple speakers. Audio samples were organized by label, and speaker grouping was used when preparing separate training, validation, and test sets to reduce speaker leakage.

The deployment workflow is:

1. Collect and organize labeled WAV recordings.
2. Prepare the dataset and extract log-Mel features.
3. Train the V6.2 CNN in floating-point precision.
4. Convert the trained model to a fully INT8-quantized TensorFlow Lite model.
5. Embed the quantized model in the ESP32-S3 firmware as a C++ byte array.
6. Run feature extraction, input quantization, CNN inference, and command gating locally.

### Model Evaluation

The following results are from the PC evaluation of the deployed V6.2 model on the held-out test split (93 test samples, including 84 command samples).

| Metric | Result |
|---|---:|
| Float32 test accuracy (without gate) | 84.95% |
| INT8 test accuracy (without gate) | 83.87% |
| INT8 test accuracy (with VAD gate) | 89.25% |
| INT8 command-only accuracy (with VAD gate) | 92.86% |
| Model parameters | 93,245 |
| Float32 parameter storage (estimated, weights only) | 364.24 KiB |
| INT8 TensorFlow Lite model file | 99.27 KiB (101,648 bytes) |

The Float32 parameter storage estimate is not the measured size of a serialized Float32 model file. Command-only accuracy is evaluated on the command subset rather than all test samples. The gated results and ungated results represent different evaluation conditions.

PC test accuracy is not a measurement of real-world ESP32-S3 recognition accuracy. A separate on-device test is needed to measure the effect of the final embedded preprocessing implementation and command gating.

## 5. Embedded Performance Optimization

Initial measurements indicated that signal preprocessing was the main latency bottleneck, rather than CNN inference. Two optimizations were applied without changing the CNN architecture, input feature dimensions, or trained model weights:

1. **Float32 VAD:** Replaced double-precision arithmetic in the VAD high-pass filter and energy calculation with single-precision arithmetic.
2. **Sparse Mel filterbank computation:** Precomputed the non-zero frequency-bin range of each Mel filter and skipped multiplication by zero-valued weights outside that range.

### Latency Results

| Implementation | Signal preprocessing |
|---|---:|
| Original implementation | ~1,074 ms |
| Float32 VAD | ~874 ms |
| Float32 VAD + sparse Mel filterbank | 209.1 ms (mean) |

| Final implementation | Mean latency (6 device runs) |
|---|---:|
| Signal preprocessing | 209.1 ms |
| CNN inference | 78.7 ms |
| Total recognition processing | 295.6 ms |

Signal preprocessing latency was reduced by approximately **80.5%**, a **5.14× speedup** relative to the original measurement.

The final measurements exclude the three-second audio recording, wake-word detection, and camera action execution. The total recognition time includes additional processing beyond feature extraction and CNN inference. These are preliminary timing measurements from six device runs, not a controlled accuracy benchmark. The sparse Mel implementation preserves the original non-zero weights and accumulation order, but the optimized preprocessing should still be evaluated on the same test recordings before claiming unchanged recognition accuracy.

## 6. Hardware Requirements

- Freenove ESP32-S3 WROOM development board (8 MB Flash / 8 MB PSRAM)
- OV3660 camera module
- INMP441 I²S microphone
- Red, green, and yellow LEDs
- Current-limiting resistors (e.g., 330 Ω)
- Jumper wires and USB cable

### Microphone wiring

| INMP441 | ESP32-S3 |
|---|---|
| SCK / BCLK | GPIO41 |
| WS / LRCLK | GPIO42 |
| SD | GPIO39 |
| L/R | GND |
| VDD | 3.3 V |
| GND | GND |

### LED wiring

| LED | GPIO |
|---|---|
| Red | GPIO1 |
| Green | GPIO21 |
| Yellow | GPIO38 |

Verify the LED GPIO assignments against the final firmware and board pinout before wiring. The camera pin assignments are defined in the camera control header. Use a current-limiting resistor in series with each LED.

## 7. Software Requirements

- Visual Studio Code
- PlatformIO IDE extension
- ESP-IDF framework (development version: 5.5.3)
- Espressif ESP-SR (WakeNet9)
- TensorFlow Lite Micro
- Git
- Python 3 (for dataset collection, preprocessing, and model training)

PlatformIO manages the embedded build environment. Refer to the firmware configuration and dependency manifests for exact build settings and component versions.

## 8. Repository Structure

The following shows the main firmware files, the dataset collection tools, and the V6.2 training script and model artifacts.

```text
ESP32-S3-Voice-Controlled-Camera/
├── platformio.ini
├── partitions.csv
├── sdkconfig.defaults
├── src/
│   ├── main.cpp
│   ├── camera_control.h
│   ├── wifi_server.h
│   ├── audio_capture.h
│   ├── audio_features.cpp
│   ├── audio_features.h
│   ├── cnn_inference.cpp
│   ├── cnn_inference.h
│   ├── mel_weights.h
│   ├── model_data.cpp
│   ├── model_data.h
│   ├── CMakeLists.txt
│   └── idf_component.yml
├── dataset_collection/
│   ├── collect_data.py
│   └── esp32_recorder/
│       ├── platformio.ini
│       └── src/
├── cnn_training/
│   ├── train_v6_2.py
│   ├── vad_v6.py
│   ├── outputs_v6_2/       # Train/validation/test split CSVs
│   └── models_v6_2/        # Keras/TFLite models, feature config, evaluation plots
├── .gitignore
└── README.md
```

| File | Purpose |
|---|---|
| `src/main.cpp` | WakeNet activation, command recognition, tasks, and camera command dispatch |
| `src/audio_capture.h` | Command audio capture |
| `src/audio_features.cpp` | VAD, speech alignment, FFT, and log-Mel feature extraction |
| `src/mel_weights.h` | Mel filterbank coefficients |
| `src/cnn_inference.cpp` | TensorFlow Lite Micro setup, quantization, CNN inference, and VAD gating |
| `src/model_data.cpp` | Embedded INT8 CNN model |
| `src/camera_control.h` | Camera operations, image effects, photo capture, and LED control |
| `src/wifi_server.h` | Browser interface, streaming, photo access, and status updates |

The main firmware and the dataset recorder are separate PlatformIO projects that must be built and uploaded separately.

## 9. Build and Run the Main Firmware

1. Install Visual Studio Code, the PlatformIO IDE extension, and Git.
2. Clone this repository and open its root folder in VS Code.
3. Verify the hardware configuration and Wi-Fi settings before building.
4. Connect the ESP32-S3 over USB and build the firmware using PlatformIO.
5. Upload the firmware, then open Serial Monitor.

Alternatively, from the repository root with PlatformIO CLI installed:

```bash
pio run
pio run --target upload
pio device monitor
```

The firmware starts its own Wi-Fi access point. Connect your computer or phone to the SSID `ESP32-Voice-Camera` (the default password is defined in `src/wifi_server.h`; change it before deployment), then open `http://192.168.4.1/` in a browser to access the camera interface.

Say **"Hi ESP"**, wait for the wake-up indication, and try the supported commands. For example, say "Open camera" to start the live stream, "Next mode" to change the image effect, and "Take a picture" to capture a photo.

## 10. Audio Dataset Collection

The dataset recorder is a separate firmware project, not part of the main camera firmware build.

1. Open `dataset_collection/esp32_recorder/` in VS Code.
2. Build and upload the recorder using PlatformIO. This replaces the currently running camera firmware on the board.
3. Connect the computer to the recorder's Wi-Fi access point, `ESP32-Audio-Dataset`.
4. Request a recording using the HTTP endpoint `http://192.168.4.1/record`.
5. Use `dataset_collection/collect_data.py` to download and organize recorded audio into labeled directories. Refer to the script's configuration and command-line options.

Each recording contains approximately three seconds of 16 kHz, mono, 16-bit PCM audio stored in WAV format.

Dataset categories:

- `open_camera`
- `close_camera`
- `next_mode`
- `take_picture`
- `unknown`
- `silence`

Do not publish recordings of participants without their consent.

## 11. Project Status and Future Work

The custom INT8 CNN has been deployed on the ESP32-S3, replacing MultiNet6 for command recognition while retaining WakeNet9 for wake-word detection. Local command recognition, camera streaming, image effects, photo capture, LED feedback, and preprocessing optimization have been implemented.

Further evaluation can focus on:

- Recognition accuracy and false activation rates in real-world environments
- Paired testing of the original and optimized preprocessing on identical recordings
- Actual TensorFlow Lite Micro tensor arena usage and total runtime RAM consumption
- More speakers, background noise, and non-command examples

## 12. Notes for Contributors

- Use the correct `platformio.ini` for the firmware being built.
- Keep the main camera firmware and recorder configurations separate.
- Do not commit generated `.pio/` or `build/` directories.
- Do not commit private Wi-Fi credentials, API keys, or audio recordings without permission.
- Preserve the deployed model, feature extraction parameters, and class mapping when changing the inference pipeline.
- Validate firmware changes on the ESP32-S3 before merging.
