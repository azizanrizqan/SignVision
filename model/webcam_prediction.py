# ============================================================
# SIGNVISION
# ASL ALPHABET RECOGNITION
# WEBCAM + TEXT BUILDER + KEYBOARD CONTROL
# ============================================================

import os
import time
from collections import deque, Counter

import cv2
import numpy as np
import tensorflow as tf


# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "best_mobilenetv2_stage1.keras"
)

IMG_SIZE = (224, 224)

CAMERA_INDEX = 0

PREDICTION_INTERVAL = 0.3

HISTORY_SIZE = 7

CONFIDENCE_THRESHOLD = 70.0

STABLE_COUNT_REQUIRED = 4

LETTER_COOLDOWN = 1.2


# ============================================================
# CLASS NAMES
# ============================================================

class_names = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I",
    "J", "K", "L", "M", "N", "O", "P", "Q", "R",
    "S", "T", "U", "V", "W", "X", "Y", "Z",
    "del", "nothing", "space"
]


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("SIGNVISION")
print("ASL ALPHABET RECOGNITION")
print("=" * 60)

print("\nLoading model...")

if not os.path.exists(MODEL_PATH):
    print("ERROR: Model tidak ditemukan:")
    print(MODEL_PATH)
    exit()

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model berhasil dimuat.")
print("Jumlah kelas:", len(class_names))


# ============================================================
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(
    CAMERA_INDEX
)

if not cap.isOpened():
    print("ERROR: Webcam tidak dapat dibuka.")
    exit()

print("\nWebcam aktif.")
print("Kontrol:")
print("SPACE     = tambah spasi")
print("BACKSPACE = hapus 1 karakter")
print("ENTER     = hapus seluruh teks")
print("ESC       = keluar")


# ============================================================
# VARIABLES
# ============================================================

prediction_history = deque(
    maxlen=HISTORY_SIZE
)

last_prediction_time = 0

last_stable_label = None

stable_count = 0

last_added_time = 0

text_result = ""

confidence = 0.0


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Mirror webcam
    frame = cv2.flip(
        frame,
        1
    )

    height, width = frame.shape[:2]


    # ========================================================
    # ROI
    # ========================================================

    roi_size = min(
        450,
        height - 80,
        width - 80
    )

    x1 = (
        width - roi_size
    ) // 2

    y1 = (
        height - roi_size
    ) // 2

    x2 = x1 + roi_size
    y2 = y1 + roi_size


    roi = frame[
        y1:y2,
        x1:x2
    ]


    # ========================================================
    # PREDICTION
    # ========================================================

    current_time = time.time()

    if (
        current_time -
        last_prediction_time
        >=
        PREDICTION_INTERVAL
    ):

        # Resize
        image = cv2.resize(
            roi,
            IMG_SIZE,
            interpolation=cv2.INTER_AREA
        )

        # BGR -> RGB
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Float32
        image = image.astype(
            np.float32
        )

        # MobileNetV2 preprocessing
        image = tf.keras.applications.mobilenet_v2.preprocess_input(
            image
        )

        # Batch dimension
        image = np.expand_dims(
            image,
            axis=0
        )

        # Prediction
        predictions = model.predict(
            image,
            verbose=0
        )[0]

        predicted_index = np.argmax(
            predictions
        )

        current_label = class_names[
            predicted_index
        ]

        confidence = (
            predictions[predicted_index]
            * 100
        )


        # ====================================================
        # CONFIDENCE FILTER
        # ====================================================

        if confidence >= CONFIDENCE_THRESHOLD:
            prediction_history.append(
                current_label
            )
        else:
            prediction_history.append(
                "nothing"
            )


        # ====================================================
        # MAJORITY VOTING
        # ====================================================

        counter = Counter(
            prediction_history
        )

        stable_label = (
            counter.most_common(1)[0][0]
        )


        # ====================================================
        # STABILITY
        # ====================================================

        if stable_label == last_stable_label:

            stable_count += 1

        else:

            stable_count = 1

            last_stable_label = stable_label


        # ====================================================
        # ADD GESTURE TO TEXT
        # ====================================================

        if (
            stable_count >= STABLE_COUNT_REQUIRED
            and
            stable_label not in [
                "nothing",
                "space",
                "del"
            ]
            and
            current_time - last_added_time
            >= LETTER_COOLDOWN
        ):

            # Tambahkan huruf
            text_result += stable_label

            last_added_time = current_time

            print(
                "Huruf:",
                stable_label,
                "| Text:",
                text_result
            )

            stable_count = 0


        # ====================================================
        # GESTURE SPACE
        # ====================================================

        elif (
            stable_count >= STABLE_COUNT_REQUIRED
            and
            stable_label == "space"
            and
            current_time - last_added_time
            >= LETTER_COOLDOWN
        ):

            text_result += " "

            last_added_time = current_time

            print(
                "SPACE | Text:",
                text_result
            )

            stable_count = 0


        # ====================================================
        # GESTURE DELETE
        # ====================================================

        elif (
            stable_count >= STABLE_COUNT_REQUIRED
            and
            stable_label == "del"
            and
            current_time - last_added_time
            >= LETTER_COOLDOWN
        ):

            if len(text_result) > 0:
                text_result = text_result[:-1]

            last_added_time = current_time

            print(
                "DELETE | Text:",
                text_result
            )

            stable_count = 0


        last_prediction_time = current_time


    # ========================================================
    # ROI BORDER
    # ========================================================

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )


    # ========================================================
    # TEXT DISPLAY
    # ========================================================

    cv2.rectangle(
        frame,
        (15, 15),
        (width - 15, 80),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        text_result,
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


    # ========================================================
    # CURRENT GESTURE
    # ========================================================

    display_label = (
        last_stable_label
        if last_stable_label
        else "nothing"
    )

    cv2.putText(
        frame,
        f"Gesture: {display_label}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )


    # ========================================================
    # CONFIDENCE
    # ========================================================

    cv2.putText(
        frame,
        f"Confidence: {confidence:.1f}%",
        (20, 155),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )


    # ========================================================
    # INSTRUCTIONS
    # ========================================================

    cv2.putText(
        frame,
        "SPACE = Spasi | BACKSPACE = Hapus | ENTER = Clear",
        (20, height - 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        "ESC = Keluar",
        (20, height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )


    # ========================================================
    # SHOW
    # ========================================================

    cv2.imshow(
        "SignVision - ASL Recognition",
        frame
    )


    # ========================================================
    # KEYBOARD INPUT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF


    # SPACE
    if key == 32:

        text_result += " "

        print(
            "KEYBOARD SPACE | Text:",
            text_result
        )


    # BACKSPACE
    elif key == 8:

        if len(text_result) > 0:
            text_result = text_result[:-1]

        print(
            "KEYBOARD BACKSPACE | Text:",
            text_result
        )


    # ENTER
    elif key == 13:

        text_result = ""

        print(
            "KEYBOARD ENTER | Text dikosongkan"
        )


    # ESC
    elif key == 27:

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

print()
print("=" * 60)
print("PROGRAM SELESAI")
print("HASIL AKHIR:")
print(text_result)
print("=" * 60)