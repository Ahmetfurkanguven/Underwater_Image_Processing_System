import cv2
from src.pipeline.run_pipeline import run_pipeline


def main():
    cap = cv2.VideoCapture(0)  # Gerekirse Pi/Jetson'da index veya GStreamer değişir.

    if not cap.isOpened():
        print("Kamera açılamadı.")
        return

    print("Realtime pipeline başlatıldı. Çıkmak için 'q'.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame alınamadı.")
            break

        # pipeline
        out = run_pipeline(frame, mode="default")

        # yan yana göster
        both = cv2.hconcat([
            cv2.resize(frame, (640, 360)),
            cv2.resize(out, (640, 360))
        ])

        cv2.imshow("Raw | Enhanced", both)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
