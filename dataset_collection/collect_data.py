
from pathlib import Path
from datetime import datetime
from urllib.request import urlopen
import io
import wave

ESP32_URL = "http://192.168.4.1/record"

LABELS = [
    "open_camera",
    "close_camera",
    "next_mode",
    "take_picture",
    "unknown",
    "silence",
]

print("ESP32-S3 Speech Dataset Collector")
print("Available labels:", ", ".join(LABELS))

speaker = input("Speaker ID (e.g. speaker01): ").strip()
label = input("Command label: ").strip().lower()

if not speaker or label not in LABELS:
    raise ValueError("Invalid speaker or label")

output_dir = Path("dataset") / label
output_dir.mkdir(parents=True, exist_ok=True)

while True:
    answer = input(
        "\nPress ENTER to record, or q to quit: "
    ).strip().lower()

    if answer == "q":
        break

    print("Recording... Speak while the ESP32 LED is ON.")

    try:
        with urlopen(ESP32_URL, timeout=15) as response:
            wav_bytes = response.read()

        # Validate WAV before saving
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            channels = wav.getnchannels()
            sample_rate = wav.getframerate()
            sample_width = wav.getsampwidth()
            frames = wav.getnframes()

        duration = frames / sample_rate

        if (
            channels != 1
            or sample_rate != 16000
            or sample_width != 2
            or abs(duration - 3.0) > 0.01
        ):
            print("Unexpected WAV format. Recording not saved.")
            continue

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        filename = output_dir / (
            f"{speaker}_{timestamp}.wav"
        )

        filename.write_bytes(wav_bytes)

        print(f"Saved: {filename}")
        print(f"Duration: {duration:.2f} seconds")

    except Exception as error:
        print(f"Recording failed: {error}")
