
import os
import random
import tarfile
import urllib.request
from pathlib import Path
from itertools import combinations

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)


# ============================================================
# 1. KONFIGURASI
# ============================================================

SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
MAX_IMAGES_PER_CLASS = 100
EPOCHS = 20

CLASS_NAMES = [
    "daisy",
    "dandelion",
    "roses",
    "sunflowers",
    "tulips"
]

NUM_CLASSES = len(CLASS_NAMES)

DATASET_URL = (
    "https://storage.googleapis.com/"
    "download.tensorflow.org/example_images/flower_photos.tgz"
)

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path.home() / ".keras" / "datasets"

MODEL_PATH = SCRIPT_DIR / "mobilenetv2_bunga.keras"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# 2. MENCARI DAN MENGUNDUH DATASET
# ============================================================

def is_valid_dataset(folder):
    """Memeriksa apakah folder memiliki lima kelas bunga."""

    if not folder.is_dir():
        return False

    return all(
        (folder / class_name).is_dir()
        for class_name in CLASS_NAMES
    )


def find_existing_dataset():
    """Mencari dataset di beberapa lokasi penyimpanan."""

    candidates = [
        DATA_ROOT / "flower_photos",
        SCRIPT_DIR / "flower_photos",
        SCRIPT_DIR / "dataset" / "flower_photos",
    ]

    for folder in candidates:
        if is_valid_dataset(folder):
            return folder

    # Mencari folder hasil ekstraksi di dalam cache Keras.
    if DATA_ROOT.exists():
        for folder in DATA_ROOT.rglob("flower_photos"):
            if is_valid_dataset(folder):
                return folder

    return None


def download_dataset():
    """Mengunduh dan mengekstrak dataset jika belum tersedia."""

    print("\n" + "=" * 65)
    print("PERSIAPAN DATASET FLOWER PHOTOS")
    print("=" * 65)

    existing_folder = find_existing_dataset()

    if existing_folder is not None:
        print("[INFO] Dataset ditemukan.")
        print(f"[INFO] Lokasi: {existing_folder}")
        return existing_folder

    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    archive_path = DATA_ROOT / "flower_photos.tgz"

    if not archive_path.exists():
        print("[INFO] Mengunduh dataset bunga...")

        urllib.request.urlretrieve(
            DATASET_URL,
            archive_path
        )

        print("[INFO] Download selesai.")

    else:
        print("[INFO] File dataset .tgz sudah tersedia.")

    print("[INFO] Mengekstrak dataset...")

    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(
                path=DATA_ROOT,
                filter="data"
            )

    except Exception as error:
        raise RuntimeError(
            f"Gagal mengekstrak dataset: {error}"
        )

    dataset_folder = find_existing_dataset()

    if dataset_folder is None:
        raise FileNotFoundError(
            "Folder flower_photos tidak ditemukan setelah ekstraksi. "
            f"Periksa isi folder: {DATA_ROOT}"
        )

    print("[INFO] Dataset berhasil disiapkan.")
    print(f"[INFO] Lokasi: {dataset_folder}")

    return dataset_folder


# ============================================================
# 3. MENGAMBIL DATA GAMBAR
# ============================================================

def collect_image_paths(dataset_folder):
    """Mengambil maksimal 100 gambar untuk setiap kelas."""

    print("\n" + "=" * 65)
    print("PENGUMPULAN DATA GAMBAR")
    print("=" * 65)

    image_paths = []
    image_labels = []

    valid_extensions = {
        ".jpg",
        ".jpeg",
        ".png"
    }

    for label, class_name in enumerate(CLASS_NAMES):

        class_folder = dataset_folder / class_name

        files = [
            path for path in class_folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in valid_extensions
        ]

        files = sorted(files)

        if len(files) < 5:
            raise ValueError(
                f"Kelas {class_name} hanya memiliki "
                f"{len(files)} gambar. Minimal diperlukan 5 gambar."
            )

        random.shuffle(files)

        selected_files = files[:MAX_IMAGES_PER_CLASS]

        image_paths.extend(
            [str(path) for path in selected_files]
        )

        image_labels.extend(
            [label] * len(selected_files)
        )

        print(
            f"{class_name:<15}: "
            f"{len(selected_files):>3} gambar dipilih "
            f"(tersedia {len(files)})"
        )

    image_paths = np.array(image_paths)
    image_labels = np.array(image_labels, dtype=np.int32)

    print("-" * 65)
    print(f"Total gambar: {len(image_paths)}")

    return image_paths, image_labels


# ============================================================
# 4. PEMBAGIAN DATA 60:20:20
# ============================================================

def split_dataset(image_paths, image_labels):

    print("\n" + "=" * 65)
    print("PEMBAGIAN DATASET")
    print("=" * 65)

    # 60% training dan 40% data sementara.
    train_paths, temp_paths, train_labels, temp_labels = (
        train_test_split(
            image_paths,
            image_labels,
            test_size=0.40,
            random_state=SEED,
            stratify=image_labels
        )
    )

    # Data sementara dibagi sama rata menjadi validation dan testing.
    val_paths, test_paths, val_labels, test_labels = (
        train_test_split(
            temp_paths,
            temp_labels,
            test_size=0.50,
            random_state=SEED,
            stratify=temp_labels
        )
    )

    # Memastikan tidak ada file yang muncul di lebih dari satu subset.
    train_set = set(train_paths)
    val_set = set(val_paths)
    test_set = set(test_paths)

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    print(f"Training   : {len(train_paths)} gambar")
    print(f"Validation : {len(val_paths)} gambar")
    print(f"Testing    : {len(test_paths)} gambar")

    print("\nDistribusi per kelas:")

    for label, class_name in enumerate(CLASS_NAMES):

        train_count = np.sum(train_labels == label)
        val_count = np.sum(val_labels == label)
        test_count = np.sum(test_labels == label)

        print(
            f"{class_name:<15} "
            f"Train: {train_count:>3} | "
            f"Val: {val_count:>3} | "
            f"Test: {test_count:>3}"
        )

    print("\n[INFO] Tidak ditemukan file yang tumpang tindih.")

    return (
        train_paths,
        train_labels,
        val_paths,
        val_labels,
        test_paths,
        test_labels
    )


# ============================================================
# 5. MEMBUAT PIPELINE DATASET TENSORFLOW
# ============================================================

def load_and_preprocess_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(image, tf.float32)

    return image, label


def create_tf_dataset(paths, labels, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_and_preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(1)

    return dataset


# ============================================================
# 6. MEMBANGUN MODEL MOBILENETV2
# ============================================================

def build_model():

    print("\n" + "=" * 65)
    print("PEMBANGUNAN MODEL MOBILENETV2")
    print("=" * 65)

    # Menggunakan MobileNetV2 dengan bobot ImageNet.
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    # Transfer learning: seluruh base model dibekukan.
    base_model.trainable = False

    inputs = tf.keras.Input(
        shape=(224, 224, 3)
    )

    # Data augmentation hanya aktif saat training.
    x = tf.keras.layers.RandomFlip(
        "horizontal"
    )(inputs)

    x = tf.keras.layers.RandomRotation(
        0.1
    )(x)

    x = tf.keras.layers.RandomZoom(
        0.1
    )(x)

    # Normalisasi sesuai kebutuhan MobileNetV2.
    x = tf.keras.layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1
    )(x)

    x = base_model(
        x,
        training=False
    )

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Dense(
        128,
        activation="relu"
    )(x)

    outputs = tf.keras.layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    return model


# ============================================================
# 7. MELATIH MODEL
# ============================================================

def train_model(model, train_ds, val_ds):

    print("\n" + "=" * 65)
    print("PROSES TRAINING")
    print("=" * 65)

    callbacks = [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            save_best_only=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.000001
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    print("\n[INFO] Training selesai.")
    print(f"[INFO] Model disimpan di: {MODEL_PATH}")

    return history


# ============================================================
# 8. VISUALISASI TRAINING
# ============================================================

def show_training_history(history):

    epochs_range = range(
        1,
        len(history.history["accuracy"]) + 1
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5)
    )

    axes[0].plot(
        epochs_range,
        history.history["accuracy"],
        marker="o",
        label="Training Accuracy"
    )

    axes[0].plot(
        epochs_range,
        history.history["val_accuracy"],
        marker="o",
        label="Validation Accuracy"
    )

    axes[0].set_title("Training and Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(
        epochs_range,
        history.history["loss"],
        marker="o",
        label="Training Loss"
    )

    axes[1].plot(
        epochs_range,
        history.history["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    axes[1].set_title("Training and Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


# ============================================================
# 9. EVALUASI DATA TESTING
# ============================================================

def evaluate_model(model, test_ds, test_paths, test_labels):

    print("\n" + "=" * 65)
    print("EVALUASI DATA TESTING")
    print("=" * 65)

    # Evaluasi loss dan accuracy menggunakan data testing.
    test_loss, test_accuracy = model.evaluate(
        test_ds,
        verbose=1
    )

    print(f"\nTest Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_accuracy * 100:.2f}%")

    # Prediksi dilakukan tanpa mengacak urutan data testing.
    predictions = model.predict(
        test_ds,
        verbose=1
    )

    y_pred = np.argmax(
        predictions,
        axis=1
    )

    y_true = np.asarray(test_labels)

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    correct = np.sum(y_true == y_pred)
    incorrect = np.sum(y_true != y_pred)

    print("\nHASIL KLASIFIKASI")
    print("-" * 65)
    print(f"Total data testing : {len(y_true)}")
    print(f"Prediksi benar     : {correct}")
    print(f"Prediksi salah     : {incorrect}")
    print(f"Akurasi            : {accuracy * 100:.2f}%")

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("PRECISION, RECALL, DAN F1-SCORE")
    print("=" * 65)

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    print(report)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    print("RINGKASAN METRIK")

    print(
        f"Macro Precision    : "
        f"{report_dict['macro avg']['precision']:.4f}"
    )

    print(
        f"Macro Recall       : "
        f"{report_dict['macro avg']['recall']:.4f}"
    )

    print(
        f"Macro F1-score     : "
        f"{report_dict['macro avg']['f1-score']:.4f}"
    )

    print(
        f"Weighted Precision : "
        f"{report_dict['weighted avg']['precision']:.4f}"
    )

    print(
        f"Weighted Recall    : "
        f"{report_dict['weighted avg']['recall']:.4f}"
    )

    print(
        f"Weighted F1-score  : "
        f"{report_dict['weighted avg']['f1-score']:.4f}"
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES)
    )

    print("\n" + "=" * 65)
    print("CONFUSION MATRIX")
    print("=" * 65)

    print("Urutan kelas:", CLASS_NAMES)
    print(cm)

    plt.figure(figsize=(9, 7))

    plt.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    plt.title("Confusion Matrix MobileNetV2")
    plt.colorbar()

    tick_marks = np.arange(NUM_CLASSES)

    plt.xticks(
        tick_marks,
        CLASS_NAMES,
        rotation=35,
        ha="right"
    )

    plt.yticks(
        tick_marks,
        CLASS_NAMES
    )

    threshold = cm.max() / 2 if cm.max() > 0 else 0

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                horizontalalignment="center",
                color="white" if cm[i, j] > threshold else "black"
            )

    plt.ylabel("Actual Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # DUA KELAS PALING SERING TERTUKAR
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("ANALISIS KELAS YANG PALING SERING TERTUKAR")
    print("=" * 65)

    confusion_pairs = []

    for i, j in combinations(range(NUM_CLASSES), 2):

        total_confusion = cm[i, j] + cm[j, i]

        confusion_pairs.append(
            (total_confusion, i, j)
        )

    confusion_pairs.sort(
        key=lambda item: item[0],
        reverse=True
    )

    if confusion_pairs[0][0] == 0:

        print(
            "Tidak ditemukan kesalahan klasifikasi "
            "antar kelas pada data testing."
        )

    else:

        highest, first, second = confusion_pairs[0]

        print(
            f"Dua kelas paling sering tertukar: "
            f"{CLASS_NAMES[first]} dan {CLASS_NAMES[second]}"
        )

        print(
            f"{CLASS_NAMES[first]} diprediksi sebagai "
            f"{CLASS_NAMES[second]}: {cm[first, second]} gambar"
        )

        print(
            f"{CLASS_NAMES[second]} diprediksi sebagai "
            f"{CLASS_NAMES[first]}: {cm[second, first]} gambar"
        )

        print(f"Total kesalahan dua arah: {highest}")

    # --------------------------------------------------------
    # MENAMPILKAN GAMBAR YANG SALAH DIKLASIFIKASIKAN
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("VISUALISASI GAMBAR SALAH DIKLASIFIKASIKAN")
    print("=" * 65)

    wrong_indices = np.where(
        y_true != y_pred
    )[0]

    print(f"Jumlah gambar salah: {len(wrong_indices)}")

    if len(wrong_indices) == 0:

        print("Semua gambar testing berhasil diklasifikasikan.")

    else:

        max_display = min(
            len(wrong_indices),
            15
        )

        selected_indices = wrong_indices[:max_display]

        columns = 3
        rows = int(np.ceil(max_display / columns))

        plt.figure(
            figsize=(15, 5 * rows)
        )

        for position, index in enumerate(selected_indices):

            image = plt.imread(
                test_paths[index]
            )

            actual_name = CLASS_NAMES[y_true[index]]
            predicted_name = CLASS_NAMES[y_pred[index]]

            plt.subplot(
                rows,
                columns,
                position + 1
            )

            plt.imshow(image)

            plt.title(
                f"Actual: {actual_name}\n"
                f"Predicted: {predicted_name}",
                color="red"
            )

            plt.axis("off")

        plt.suptitle(
            "Misclassified Flower Images",
            fontsize=16
        )

        plt.tight_layout()
        plt.show()

    # --------------------------------------------------------
    # ANALISIS DAN KESIMPULAN OTOMATIS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("ANALISIS HASIL")
    print("=" * 65)

    print(
        f"Model berhasil mengklasifikasikan "
        f"{correct} dari {len(y_true)} gambar testing dengan benar."
    )

    print(
        f"Terdapat {incorrect} gambar yang "
        f"salah diklasifikasikan."
    )

    print(
        f"Akurasi pengujian mencapai "
        f"{accuracy * 100:.2f}%."
    )

    print(
        f"Macro F1-score sebesar "
        f"{report_dict['macro avg']['f1-score']:.4f}."
    )

    print(
        f"Weighted F1-score sebesar "
        f"{report_dict['weighted avg']['f1-score']:.4f}."
    )

    if accuracy >= 0.90:
        print(
            "Interpretasi: model menunjukkan performa "
            "klasifikasi yang sangat baik pada data testing."
        )

    elif accuracy >= 0.80:
        print(
            "Interpretasi: model menunjukkan performa "
            "klasifikasi yang baik pada data testing."
        )

    elif accuracy >= 0.60:
        print(
            "Interpretasi: model menunjukkan performa "
            "klasifikasi yang cukup, tetapi masih memiliki "
            "ruang untuk perbaikan."
        )

    else:
        print(
            "Interpretasi: performa model masih rendah "
            "dan perlu dievaluasi lebih lanjut."
        )

    print("\nKESIMPULAN")

    print(
        "Evaluasi dilakukan menggunakan MobileNetV2 "
        "dengan pendekatan transfer learning untuk "
        "mengklasifikasikan lima kelas bunga."
    )

    print(
        "Kinerja model dinilai menggunakan accuracy, "
        "precision, recall, F1-score, dan confusion matrix "
        "pada data testing yang tidak digunakan selama training."
    )

    print(
        "Kesalahan klasifikasi dianalisis untuk mengetahui "
        "kelas bunga yang paling sering tertukar."
    )


# ============================================================
# 10. PROGRAM UTAMA
# ============================================================

def main():

    print("\n")
    print("=" * 65)
    print("KLASIFIKASI CITRA BUNGA MENGGUNAKAN MOBILENETV2")
    print("=" * 65)

    print(f"TensorFlow Version: {tf.__version__}")
    print(f"Jumlah kelas      : {NUM_CLASSES}")
    print(f"Ukuran gambar     : {IMAGE_SIZE}")
    print(f"Batch size        : {BATCH_SIZE}")
    print(f"Maksimum gambar   : {MAX_IMAGES_PER_CLASS} per kelas")
    print(f"Epoch maksimum    : {EPOCHS}")

    # 1. Download dan persiapan dataset.
    dataset_folder = download_dataset()

    # 2. Mengumpulkan gambar.
    image_paths, image_labels = collect_image_paths(
        dataset_folder
    )

    # 3. Membagi dataset.
    (
        train_paths,
        train_labels,
        val_paths,
        val_labels,
        test_paths,
        test_labels
    ) = split_dataset(
        image_paths,
        image_labels
    )

    # 4. Membuat TensorFlow dataset.
    train_ds = create_tf_dataset(
        train_paths,
        train_labels,
        training=True
    )

    val_ds = create_tf_dataset(
        val_paths,
        val_labels,
        training=False
    )

    test_ds = create_tf_dataset(
        test_paths,
        test_labels,
        training=False
    )

    # 5. Membangun model.
    model = build_model()

    # 6. Training.
    history = train_model(
        model,
        train_ds,
        val_ds
    )

    # 7. Visualisasi training.
    show_training_history(history)

    # 8. Evaluasi testing.
    evaluate_model(
        model,
        test_ds,
        test_paths,
        test_labels
    )

    print("\n" + "=" * 65)
    print("SELURUH PROSES SELESAI")
    print("=" * 65)


if __name__ == "__main__":
    main()
