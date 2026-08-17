import cv2

# ============================================================
# STEP 16 - WEBCAM TEST
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam tidak dapat dibuka.")
    exit()

print("Webcam berhasil dibuka.")
print("Tekan Q untuk keluar.")

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Frame webcam gagal dibaca.")
        break

    # Mirror agar seperti kamera depan
    frame = cv2.flip(frame, 1)

    # Tampilkan webcam
    cv2.imshow(
        "SignVision - Webcam Test",
        frame
    )

    # Tekan Q untuk keluar
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()