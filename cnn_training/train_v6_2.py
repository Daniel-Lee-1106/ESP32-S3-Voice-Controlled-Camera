########################################################
# version 6.2 CNN with on-the-fly waveform augmentation and best macro F1 checkpoint
########################################################

import csv
import json
import wave
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from vad_v6 import align_speech, detect_speech


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs_v6_2"
MODELS = ROOT / "models_v6_2"

MODELS.mkdir(parents=True, exist_ok=True)

LABELS = [
    "open_camera",
    "close_camera",
    "next_mode",
    "take_picture",
    "silence",
]

EXCLUDED_LABELS = {
    "unknown",
}

LABEL_TO_ID = {
    label: index
    for index, label in enumerate(LABELS)
}

SAMPLE_RATE = 16000
DURATION_SECONDS = 3
NUM_SAMPLES = SAMPLE_RATE * DURATION_SECONDS

FRAME_LENGTH = 512
FRAME_STEP = 256
FFT_LENGTH = 512

MEL_BINS = 40
LOWER_HZ = 80.0
UPPER_HZ = 7600.0
LOG_FLOOR = 1e-6

SEED = 42
EPOCHS = 60
BATCH_SIZE = 32
LEARNING_RATE = 0.001
USE_VAD_ALIGNMENT = True
VAD_CUTOFF_HZ = 150.0

# Augmentation is applied to training audio only, after VAD alignment.
AUGMENT_PROBABILITY = 0.80
TIME_SHIFT_MAX_MS = 100
GAIN_MIN = 0.80
GAIN_MAX = 1.20
NOISE_MIX_PROBABILITY = 0.60
NOISE_SNR_MIN_DB = 15.0
NOISE_SNR_MAX_DB = 30.0


# ============================================================
# Dataset loading
# ============================================================

def read_manifest(filename):
    path = OUTPUTS / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing manifest: {path}"
        )

    records = []
    skipped = 0

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as handle:

        reader = csv.DictReader(handle)

        required_columns = {
            "file_path",
            "label",
            "speaker_id",
        }

        if not required_columns.issubset(
            set(reader.fieldnames or [])
        ):
            raise ValueError(
                f"Missing required columns in {path}"
            )

        for row in reader:
            label = row["label"]

            if label in EXCLUDED_LABELS:
                skipped += 1
                continue

            if label not in LABEL_TO_ID:
                raise ValueError(
                    f"Unexpected label: {label}"
                )

            wav_path = Path(row["file_path"])

            if not wav_path.is_absolute():
                wav_path = ROOT / wav_path

            if not wav_path.is_file():
                raise FileNotFoundError(
                    f"Missing WAV: {wav_path}"
                )

            records.append(
                (
                    wav_path,
                    LABEL_TO_ID[label],
                    row["speaker_id"],
                )
            )

    if not records:
        raise ValueError(
            f"No usable records in {path}"
        )

    print(
        f"{filename}: kept={len(records)}, "
        f"excluded={skipped}"
    )

    return records


def load_wav(path):
    with wave.open(str(path), "rb") as wav:

        if (
            wav.getnchannels() != 1
            or wav.getframerate() != SAMPLE_RATE
            or wav.getsampwidth() != 2
            or wav.getcomptype() != "NONE"
            or not (
                2.8
                <= wav.getnframes() / SAMPLE_RATE
                <= 3.2
            )
        ):
            raise ValueError(
                f"Unexpected WAV format: {path}"
            )

        raw = wav.readframes(
            wav.getnframes()
        )

    pcm = np.frombuffer(
        raw,
        dtype="<i2",
    ).astype(np.float32)

    if len(pcm) < NUM_SAMPLES:
        pcm = np.pad(
            pcm,
            (0, NUM_SAMPLES - len(pcm)),
        )

    pcm = pcm[:NUM_SAMPLES]

    return pcm / 32768.0


# ============================================================
# Log-Mel feature extraction
# ============================================================

MEL_MATRIX = tf.signal.linear_to_mel_weight_matrix(
    num_mel_bins=MEL_BINS,
    num_spectrogram_bins=FFT_LENGTH // 2 + 1,
    sample_rate=SAMPLE_RATE,
    lower_edge_hertz=LOWER_HZ,
    upper_edge_hertz=UPPER_HZ,
    dtype=tf.float32,
)


@tf.function
def extract_log_mel(audio):

    stft = tf.signal.stft(
        audio,
        frame_length=FRAME_LENGTH,
        frame_step=FRAME_STEP,
        fft_length=FFT_LENGTH,
        pad_end=False,
    )

    power = tf.square(
        tf.abs(stft)
    )

    mel_power = tf.matmul(
        power,
        MEL_MATRIX,
    )

    log_mel = tf.math.log(
        tf.maximum(
            mel_power,
            LOG_FLOOR,
        )
    )

    return log_mel


def load_features(records, split_name, return_audio=False):

    features = []
    labels = []
    vad_rows = []
    detected = []
    audio_clips = [] if return_audio else None

    for index, (
        path,
        label_id,
        _,
    ) in enumerate(records, start=1):

        audio = load_wav(path)
        vad = detect_speech(audio, sample_rate=SAMPLE_RATE, cutoff_hz=VAD_CUTOFF_HZ)
        detected.append(vad["detected"])
        vad_rows.append({
            "split": split_name,
            "file_path": str(path),
            "label": LABELS[label_id],
            "detected": int(vad["detected"]),
            "start_ms": "" if vad["start_ms"] is None else vad["start_ms"],
            "noise_floor": vad["noise_floor"],
            "threshold": vad["threshold"],
            "max_rms": vad["max_rms"],
        })

        if USE_VAD_ALIGNMENT and label_id != LABEL_TO_ID["silence"]:
            audio = align_speech(audio, sample_rate=SAMPLE_RATE, cutoff_hz=VAD_CUTOFF_HZ)

        if return_audio:
            audio_clips.append(audio.copy())

        feature = extract_log_mel(
            tf.convert_to_tensor(audio)
        ).numpy()

        features.append(feature)
        labels.append(label_id)

        if (
            index % 100 == 0
            or index == len(records)
        ):
            print(
                f"{split_name}: processed "
                f"{index}/{len(records)} WAV files"
            )

    x = np.stack(
        features
    ).astype(np.float32)

    y = np.array(
        labels,
        dtype=np.int32,
    )

    report_path = MODELS / f"vad_diagnostics_{split_name.lower()}.csv"
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(vad_rows[0]))
        writer.writeheader()
        writer.writerows(vad_rows)

    detected = np.asarray(detected, dtype=bool)
    print(f"{split_name} VAD detected: {detected.sum()}/{len(detected)}")
    for class_id, label in enumerate(LABELS):
        mask = y == class_id
        print(f"  {label}: {detected[mask].sum()}/{mask.sum()} detected")

    if return_audio:
        return x, y, detected, np.stack(audio_clips).astype(np.float32)
    return x, y, detected


# ============================================================
# Training-only waveform augmentation
# ============================================================

class AugmentedAudioDataset(tf.keras.utils.PyDataset):
    """Generate fresh augmented Log-Mel batches each training epoch."""

    def __init__(self, audio, labels, mean, std, class_weights, batch_size=32):
        super().__init__(workers=1, use_multiprocessing=False)
        self.audio = np.asarray(audio, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int32)
        self.mean = float(mean)
        self.std = float(std)
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(SEED + 62)
        self.indices = np.arange(len(self.labels))
        self.weights = np.array(
            [class_weights[int(label)] for label in self.labels],
            dtype=np.float32,
        )
        self.silence_audio = self.audio[self.labels == LABEL_TO_ID["silence"]]
        if len(self.silence_audio) == 0:
            raise ValueError("Training split must contain silence examples")
        self.on_epoch_end()

    def __len__(self):
        return (len(self.indices) + self.batch_size - 1) // self.batch_size

    def on_epoch_end(self):
        self.rng.shuffle(self.indices)

    def _augment(self, audio, label):
        result = audio.copy()
        if label == LABEL_TO_ID["silence"]:
            return result
        if self.rng.random() >= AUGMENT_PROBABILITY:
            return result

        # Shift aligned audio with zero padding; do not wrap samples around.
        max_shift = int(SAMPLE_RATE * TIME_SHIFT_MAX_MS / 1000)
        shift = int(self.rng.integers(-max_shift, max_shift + 1))
        if shift > 0:
            result[shift:] = audio[:-shift]
            result[:shift] = 0.0
        elif shift < 0:
            offset = -shift
            result[:-offset] = audio[offset:]
            result[-offset:] = 0.0

        gain = float(self.rng.uniform(GAIN_MIN, GAIN_MAX))
        result *= gain

        if self.rng.random() < NOISE_MIX_PROBABILITY:
            noise = self.silence_audio[
                int(self.rng.integers(0, len(self.silence_audio)))
            ].copy()
            if self.rng.random() < 0.5:
                noise = np.roll(noise, int(self.rng.integers(0, len(noise))))

            signal_rms = float(np.sqrt(np.mean(result * result)))
            noise_rms = float(np.sqrt(np.mean(noise * noise)))
            if signal_rms > 1e-6 and noise_rms > 1e-7:
                snr_db = float(self.rng.uniform(NOISE_SNR_MIN_DB, NOISE_SNR_MAX_DB))
                target_noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))
                result += noise * (target_noise_rms / noise_rms)

        return np.clip(result, -1.0, 1.0).astype(np.float32)

    def __getitem__(self, index):
        selection = self.indices[
            index * self.batch_size:(index + 1) * self.batch_size
        ]
        batch_audio = np.stack([
            self._augment(self.audio[int(i)], int(self.labels[int(i)]))
            for i in selection
        ]).astype(np.float32)
        batch_mel = extract_log_mel(tf.convert_to_tensor(batch_audio)).numpy()
        batch_features = ((batch_mel - self.mean) / self.std)[..., np.newaxis]
        return (
            batch_features.astype(np.float32),
            self.labels[selection],
            self.weights[selection],
        )


# ============================================================
# CNN V4: V1 architecture with five output classes
# ============================================================

def make_model(input_shape):

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(
                shape=input_shape
            ),

            tf.keras.layers.Conv2D(
                filters=8,
                kernel_size=3,
                padding="same",
                activation="relu",
            ),

            tf.keras.layers.MaxPooling2D(
                pool_size=2
            ),

            tf.keras.layers.Conv2D(
                filters=16,
                kernel_size=3,
                padding="same",
                activation="relu",
            ),

            tf.keras.layers.MaxPooling2D(
                pool_size=2
            ),

            tf.keras.layers.Conv2D(
                filters=24,
                kernel_size=3,
                padding="same",
                activation="relu",
            ),

            tf.keras.layers.MaxPooling2D(
                pool_size=2
            ),

            tf.keras.layers.Flatten(),

            tf.keras.layers.Dense(
                units=32,
                activation="relu",
            ),

            tf.keras.layers.Dense(
                units=len(LABELS),
                activation="softmax",
            ),
        ],
        name="esp32_command_cnn_v6_1",
    )

    return model


# ============================================================
# Evaluation
# ============================================================

def print_report(y_true, y_pred, title):

    matrix = np.zeros(
        (
            len(LABELS),
            len(LABELS),
        ),
        dtype=np.int32,
    )

    for truth, prediction in zip(
        y_true,
        y_pred,
    ):
        matrix[
            int(truth),
            int(prediction),
        ] += 1

    accuracy = float(
        np.mean(y_true == y_pred)
    )

    print(
        f"\n{title} accuracy: {accuracy:.4f}"
    )

    print(
        f"{'Class':<18} "
        f"{'Precision':>10} "
        f"{'Recall':>10} "
        f"{'F1':>10} "
        f"{'Support':>9}"
    )

    f1_scores = []

    for index, label in enumerate(LABELS):

        tp = matrix[index, index]

        support = matrix[
            index, :
        ].sum()

        predicted = matrix[
            :, index
        ].sum()

        precision = (
            tp / predicted
            if predicted
            else 0.0
        )

        recall = (
            tp / support
            if support
            else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall
            else 0.0
        )

        f1_scores.append(f1)

        print(
            f"{label:<18} "
            f"{precision:>10.3f} "
            f"{recall:>10.3f} "
            f"{f1:>10.3f} "
            f"{support:>9}"
        )

    macro_f1 = float(
        np.mean(f1_scores)
    )

    print(
        f"Macro F1: {macro_f1:.4f}"
    )

    command_ids = [
        LABEL_TO_ID["open_camera"],
        LABEL_TO_ID["close_camera"],
        LABEL_TO_ID["next_mode"],
        LABEL_TO_ID["take_picture"],
    ]

    command_mask = np.isin(
        y_true,
        command_ids,
    )

    if np.any(command_mask):
        command_accuracy = float(
            np.mean(
                y_true[command_mask]
                == y_pred[command_mask]
            )
        )

        print(
            f"Command-only accuracy: "
            f"{command_accuracy:.4f}"
        )

    return matrix


def save_confusion_matrix(
    matrix,
    filename,
    title,
):

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    ax.imshow(
        matrix,
        cmap="Blues",
    )

    ax.set_xticks(
        range(len(LABELS)),
        LABELS,
        rotation=45,
        ha="right",
    )

    ax.set_yticks(
        range(len(LABELS)),
        LABELS,
    )

    ax.set_xlabel(
        "Predicted label"
    )

    ax.set_ylabel(
        "True label"
    )

    ax.set_title(title)

    for row in range(len(LABELS)):
        for col in range(len(LABELS)):

            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
            )

    fig.tight_layout()

    fig.savefig(
        MODELS / filename,
        dpi=160,
    )

    plt.close(fig)


def save_history(history):

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9, 8),
    )

    epochs = range(
        1,
        len(history.history["loss"]) + 1,
    )

    axes[0].plot(
        epochs,
        history.history["accuracy"],
        label="Train accuracy",
    )

    axes[0].plot(
        epochs,
        history.history["val_accuracy"],
        label="Validation accuracy",
    )

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    axes[1].plot(
        epochs,
        history.history["loss"],
        label="Train loss",
    )

    axes[1].plot(
        epochs,
        history.history["val_loss"],
        label="Validation loss",
    )

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.2)

    if "val_macro_f1" in history.history:
        best_epoch = int(np.argmax(history.history["val_macro_f1"])) + 1
        for ax in axes:
            ax.axvline(best_epoch, linestyle="--", alpha=0.5)

    fig.tight_layout()

    fig.savefig(
        MODELS / "training_history.png",
        dpi=160,
    )

    plt.close(fig)


# ============================================================
# INT8 TFLite export
# ============================================================

def export_int8(model, train_features):

    rng = np.random.default_rng(
        SEED
    )

    indices = rng.choice(
        len(train_features),
        size=min(
            100,
            len(train_features),
        ),
        replace=False,
    )

    def representative_data():

        for index in indices:

            sample = train_features[
                index:index + 1
            ].astype(np.float32)

            yield [sample]

    converter = (
        tf.lite.TFLiteConverter
        .from_keras_model(model)
    )

    converter.optimizations = [
        tf.lite.Optimize.DEFAULT
    ]

    converter.representative_dataset = (
        representative_data
    )

    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]

    converter.inference_input_type = (
        tf.int8
    )

    converter.inference_output_type = (
        tf.int8
    )

    model_bytes = converter.convert()

    model_path = (
        MODELS / "command_cnn_int8.tflite"
    )

    model_path.write_bytes(
        model_bytes
    )

    print(
        f"INT8 TFLite model saved: "
        f"{model_path} "
        f"({len(model_bytes)} bytes)"
    )

    return model_path


def predict_int8(model_path, features):

    interpreter = tf.lite.Interpreter(
        model_path=str(model_path)
    )

    interpreter.allocate_tensors()

    input_info = (
        interpreter.get_input_details()[0]
    )

    output_info = (
        interpreter.get_output_details()[0]
    )

    if (
        input_info["dtype"] != np.int8
        or output_info["dtype"] != np.int8
    ):
        raise ValueError(
            "Expected fully INT8 model input and output"
        )

    scale, zero_point = (
        input_info["quantization"]
    )

    if scale <= 0:
        raise ValueError(
            "Invalid input quantization scale"
        )

    predictions = []

    for feature in features:

        quantized = np.clip(
            np.rint(
                feature / scale + zero_point
            ),
            -128,
            127,
        ).astype(np.int8)

        interpreter.set_tensor(
            input_info["index"],
            quantized[np.newaxis, ...],
        )

        interpreter.invoke()

        scores = interpreter.get_tensor(
            output_info["index"]
        )[0]

        prediction = int(
            np.argmax(scores)
        )

        predictions.append(
            prediction
        )

    print(
        f"INT8 input quantization: "
        f"scale={scale}, "
        f"zero_point={zero_point}"
    )

    print(
        f"INT8 output quantization: "
        f"{output_info['quantization']}"
    )

    return np.array(
        predictions,
        dtype=np.int32,
    )


def macro_f1_score(y_true, y_pred):
    scores = []
    for class_id in range(len(LABELS)):
        tp = np.sum((y_true == class_id) & (y_pred == class_id))
        fp = np.sum((y_true != class_id) & (y_pred == class_id))
        fn = np.sum((y_true == class_id) & (y_pred != class_id))
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    return float(np.mean(scores))


class ValidationMacroF1(tf.keras.callbacks.Callback):
    def __init__(self, features, labels):
        super().__init__()
        self.features = features
        self.labels = labels

    def on_epoch_end(self, epoch, logs=None):
        predictions = np.argmax(
            self.model.predict(self.features, verbose=0), axis=1
        )
        score = macro_f1_score(self.labels, predictions)
        logs["val_macro_f1"] = score
        print(f" - val_macro_f1: {score:.4f}")


def apply_silence_gate(predictions, detected):
    result = np.asarray(predictions, dtype=np.int32).copy()
    result[~detected] = LABEL_TO_ID["silence"]
    return result


# ============================================================
# Main training pipeline
# ============================================================

def main():

    tf.keras.utils.set_random_seed(
        SEED
    )

    # --------------------------------------------------------
    # Read original manifests and exclude unknown
    # --------------------------------------------------------

    train_records = read_manifest(
        "train.csv"
    )

    val_records = read_manifest(
        "val.csv"
    )

    test_records = read_manifest(
        "test.csv"
    )

    # --------------------------------------------------------
    # Verify speaker-independent splits
    # --------------------------------------------------------

    train_speakers = {
        record[2]
        for record in train_records
    }

    val_speakers = {
        record[2]
        for record in val_records
    }

    test_speakers = {
        record[2]
        for record in test_records
    }

    if (
        train_speakers & val_speakers
        or train_speakers & test_speakers
        or val_speakers & test_speakers
    ):
        raise ValueError(
            "Speaker overlap detected between dataset splits"
        )

    print(
        f"TensorFlow version: {tf.__version__}"
    )

    print(
        f"Train: {len(train_records)}, "
        f"Val: {len(val_records)}, "
        f"Test: {len(test_records)}"
    )

    print(
        f"Classes: {len(LABELS)}"
    )

    print(
        f"Labels: {LABELS}"
    )

    # --------------------------------------------------------
    # Load and extract Log-Mel features
    # --------------------------------------------------------

    x_train, y_train, vad_train, train_audio = load_features(
        train_records,
        "Train",
        return_audio=True,
    )

    x_val, y_val, vad_val = load_features(
        val_records,
        "Val",
    )

    x_test, y_test, vad_test = load_features(
        test_records,
        "Test",
    )

    # --------------------------------------------------------
    # Normalize using training data only
    # --------------------------------------------------------

    mean = float(
        np.mean(
            x_train,
            dtype=np.float64,
        )
    )

    std = float(
        np.std(
            x_train,
            dtype=np.float64,
        )
    )

    if std < 1e-8:
        raise ValueError(
            "Training features have near-zero standard deviation"
        )

    x_train = (
        (x_train - mean) / std
    )[..., np.newaxis].astype(np.float32)

    x_val = (
        (x_val - mean) / std
    )[..., np.newaxis].astype(np.float32)

    x_test = (
        (x_test - mean) / std
    )[..., np.newaxis].astype(np.float32)

    print(
        f"Feature shape: "
        f"{x_train.shape[1:]}"
    )

    print(
        f"Train normalization: "
        f"mean={mean:.6f}, "
        f"std={std:.6f}"
    )

    # --------------------------------------------------------
    # Save feature configuration
    # --------------------------------------------------------

    config = {
        "model_version": "v6_2_highpass_150hz_vad_full_epochs_macro_f1",
        "training_epochs": EPOCHS,
        "training_augmentation": {
            "enabled": True,
            "applied_to": "train_only_after_vad_alignment",
            "probability": AUGMENT_PROBABILITY,
            "time_shift_max_ms": TIME_SHIFT_MAX_MS,
            "gain_range": [GAIN_MIN, GAIN_MAX],
            "noise_mix_probability": NOISE_MIX_PROBABILITY,
            "noise_source": "train_split_silence_only",
            "noise_snr_db_range": [NOISE_SNR_MIN_DB, NOISE_SNR_MAX_DB],
            "normalization": "clean_training_features_only",
        },
        "early_stopping": False,
        "checkpoint_monitor": "val_macro_f1",
        "architecture": "conv2d_flatten_dense",
        "model_selection": "validation_macro_f1",
        "vad_gate": "evaluated_separately_not_embedded_in_tflite",
        "labels": LABELS,
        "excluded_labels": sorted(EXCLUDED_LABELS),
        "vad_alignment": {
            "enabled": USE_VAD_ALIGNMENT,
            "method": "butterworth_highpass_energy_rms",
            "highpass_cutoff_hz": VAD_CUTOFF_HZ,
            "highpass_order": 4,
            "highpass_implementation": "scipy.signal.sosfilt",
            "highpass_detection_only": True,
            "frame_ms": 20,
            "noise_percentile": 20,
            "noise_multiplier": 3.0,
            "min_threshold": 0.001,
            "pre_roll_ms": 150,
            "target_start_ms": 200,
            "min_active_ms": 60,
            "skip_label": "silence",
        },
        "sample_rate": SAMPLE_RATE,
        "duration_seconds": DURATION_SECONDS,
        "num_samples": NUM_SAMPLES,
        "frame_length": FRAME_LENGTH,
        "frame_step": FRAME_STEP,
        "fft_length": FFT_LENGTH,
        "mel_bins": MEL_BINS,
        "lower_hz": LOWER_HZ,
        "upper_hz": UPPER_HZ,
        "log_floor": LOG_FLOOR,
        "mel_filterbank": (
            "tf.signal.linear_to_mel_weight_matrix"
        ),
        "window": "periodic_hann",
        "spectrum": "power",
        "stft_pad_end": False,
        "normalization_mean": mean,
        "normalization_std": std,
        "input_shape": list(
            x_train.shape[1:]
        ),
    }

    (
        MODELS / "feature_config.json"
    ).write_text(
        json.dumps(
            config,
            indent=2,
        ),
        encoding="utf-8",
    )

    (
        MODELS / "labels.txt"
    ).write_text(
        "\n".join(LABELS) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Calculate class weights
    # --------------------------------------------------------

    counts = Counter(
        y_train.tolist()
    )

    if any(
        counts.get(index, 0) == 0
        for index in range(len(LABELS))
    ):
        raise ValueError(
            "Every class must appear in the training split"
        )

    class_weights = {
        index: len(y_train)
        / (
            len(LABELS)
            * counts[index]
        )
        for index in range(len(LABELS))
    }

    print(
        "Class weights:",
        {
            LABELS[index]: round(
                weight,
                3,
            )
            for index, weight
            in class_weights.items()
        },
    )

    # --------------------------------------------------------
    # Build CNN V4
    # --------------------------------------------------------

    model = make_model(
        x_train.shape[1:]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    # --------------------------------------------------------
    # Training callbacks
    # --------------------------------------------------------

    best_checkpoint_path = MODELS / "best_val_macro_f1.keras"

    callbacks = [
        ValidationMacroF1(x_val, y_val),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_checkpoint_path),
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-5,
        ),
    ]

    # --------------------------------------------------------
    # Train model
    # --------------------------------------------------------

    augmented_train = AugmentedAudioDataset(
        audio=train_audio,
        labels=y_train,
        mean=mean,
        std=std,
        class_weights=class_weights,
        batch_size=BATCH_SIZE,
    )
    print(
        "Training augmentation: "
        f"probability={AUGMENT_PROBABILITY}, "
        f"shift=+/-{TIME_SHIFT_MAX_MS} ms, "
        f"gain={GAIN_MIN}-{GAIN_MAX}, "
        f"noise_snr={NOISE_SNR_MIN_DB}-{NOISE_SNR_MAX_DB} dB"
    )

    history = model.fit(
        augmented_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=2,
    )

    # --------------------------------------------------------
    # Save Keras model and training history
    # --------------------------------------------------------

    completed_epochs = len(history.history["loss"])
    best_epoch = int(np.argmax(history.history["val_macro_f1"])) + 1
    best_val_macro_f1 = float(max(history.history["val_macro_f1"]))

    print(f"Completed epochs: {completed_epochs}")
    print(f"Best validation macro F1 epoch: {best_epoch}")
    print(f"Best observed validation macro F1: {best_val_macro_f1:.4f}")

    if not best_checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing best checkpoint: {best_checkpoint_path}")

    model = tf.keras.models.load_model(best_checkpoint_path)
    print(f"Loaded best checkpoint: {best_checkpoint_path}")

    model.save(MODELS / "command_cnn.keras")
    save_history(history)

    history_keys = list(history.history)
    with (MODELS / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", *history_keys])
        for epoch_index in range(completed_epochs):
            writer.writerow([
                epoch_index + 1,
                *(history.history[key][epoch_index] for key in history_keys),
            ])

    best_val_accuracy = max(
        history.history["val_accuracy"]
    )

    best_val_loss = min(
        history.history["val_loss"]
    )

    print(
        f"Best observed validation accuracy: "
        f"{best_val_accuracy:.4f}"
    )

    print(
        f"Best observed validation loss: "
        f"{best_val_loss:.4f}"
    )

    # --------------------------------------------------------
    # Validation evaluation
    # --------------------------------------------------------

    val_predictions = np.argmax(
        model.predict(
            x_val,
            verbose=0,
        ),
        axis=1,
    )

    val_matrix = print_report(
        y_val,
        val_predictions,
        "Validation float32",
    )

    save_confusion_matrix(
        val_matrix,
        "confusion_matrix_val.png",
        "Validation confusion matrix",
    )

    gated_val = apply_silence_gate(val_predictions, vad_val)
    gated_val_matrix = print_report(y_val, gated_val, "Validation float32 with VAD gate")
    save_confusion_matrix(
        gated_val_matrix,
        "confusion_matrix_val_gated.png",
        "Validation with VAD gate",
    )

    # --------------------------------------------------------
    # Export INT8 TFLite
    # --------------------------------------------------------

    model_path = export_int8(
        model,
        x_train,
    )

    # --------------------------------------------------------
    # Float32 test evaluation
    # --------------------------------------------------------

    test_predictions_float = np.argmax(
        model.predict(
            x_test,
            verbose=0,
        ),
        axis=1,
    )

    print_report(
        y_test,
        test_predictions_float,
        "Test float32",
    )

    # --------------------------------------------------------
    # INT8 test evaluation
    # --------------------------------------------------------

    test_predictions_int8 = predict_int8(
        model_path,
        x_test,
    )

    test_matrix = print_report(
        y_test,
        test_predictions_int8,
        "Test INT8",
    )

    save_confusion_matrix(
        test_matrix,
        "confusion_matrix_test_int8.png",
        "Test INT8 confusion matrix",
    )

    gated_test = apply_silence_gate(test_predictions_int8, vad_test)
    gated_test_matrix = print_report(y_test, gated_test, "Test INT8 with VAD gate")
    save_confusion_matrix(
        gated_test_matrix,
        "confusion_matrix_test_int8_gated.png",
        "Test INT8 with VAD gate",
    )

    print(
        f"\nFinished. Outputs saved to: "
        f"{MODELS}"
    )


if __name__ == "__main__":
    main()
