import tensorflow as tf
import numpy as np
from PIL import Image
import tkinter as tk
from tkinter import filedialog

# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = "model/best_mobilenetv2_stage1.keras"

# HARUS SAMA dengan class_names saat training
class_names = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I",
    "J", "K", "L", "M", "N", "O", "P", "Q", "R",
    "S", "T", "U", "V", "W", "X", "Y", "Z",
    "del", "nothing", "space"
]

IMG_SIZE = (224, 224)

# ============================================================
# LOAD MODEL
# ============================================================

print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model berhasil dimuat.")
print("Jumlah kelas:", len(class_names))


# ============================================================
# PILIH GAMBAR
# ============================================================

root = tk.Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Pilih gambar tangan",
    filetypes=[
        ("Image files", "*.jpg *.jpeg *.png"),
        ("All files", "*.*")
    ]
)

if not image_path:
    print("Tidak ada gambar yang dipilih.")
    exit()


# ============================================================
# PREPROCESSING
# ============================================================

image = Image.open(image_path).convert("RGB")

image = image.resize(IMG_SIZE)

image_array = np.array(image, dtype=np.float32)

# MobileNetV2 preprocessing
image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
    image_array
)

# Tambahkan batch dimension
image_array = np.expand_dims(image_array, axis=0)


# ============================================================
# PREDICTION
# ============================================================

predictions = model.predict(
    image_array,
    verbose=0
)

predicted_index = np.argmax(predictions[0])

predicted_class = class_names[predicted_index]

confidence = predictions[0][predicted_index] * 100


# ============================================================
# TOP 5 PREDICTION
# ============================================================

top_indices = np.argsort(predictions[0])[-5:][::-1]


print()
print("=" * 50)
print("HASIL PREDIKSI")
print("=" * 50)

print("File       :", image_path)
print("Prediksi   :", predicted_class)
print(f"Confidence : {confidence:.2f}%")

print()
print("TOP-5 HASIL PREDIKSI")
print("-" * 50)

for rank, index in enumerate(top_indices, start=1):

    label = class_names[index]
    confidence_top = predictions[0][index] * 100

    print(
        f"{rank}. {label:8s} {confidence_top:.2f}%"
    )

print("=" * 50)