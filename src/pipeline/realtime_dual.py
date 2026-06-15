import cv2
import threading
import time
import argparse
import numpy as np

from src.pipeline.run_pipeline import run_pipeline

class CameraStream:
    """ Asenkron olarak kameradan frame okuyan yapı (Threaded).
        Raspberry Pi 4B ve Jetson Nano'da USB I/O darboğazını aşmak için gerekir. """
    def __init__(self, src=0, width=320, height=240):
        self.stream = cv2.VideoCapture(src)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        
        self.ret, self.frame = self.stream.read()
        self.stopped = False
        
    def start(self):
        threading.Thread(target=self.update, args=(), daemon=True).start()
        return self
        
    def update(self):
        while True:
            if self.stopped:
                return
            self.ret, self.frame = self.stream.read()
            
    def read(self):
        return self.frame
        
    def stop(self):
        self.stopped = True
        if self.stream.isOpened():
            self.stream.release()

def create_blank(h, w):
    """ Görüntü gelmeyen kamera için siyah ekran yer tutucusu """
    return np.zeros((h, w, 3), dtype=np.uint8)

def main():
    parser = argparse.ArgumentParser(description="Çift Kamera Real-Time (Pi/Jetson Optimizasyonlu)")
    parser.add_argument("--mode", type=str, default="minimal", help="Pipeline modu (Örn: minimal, default, clahe_first, no_bilat)")
    parser.add_argument("--src1", type=int, default=0, help="1. Kamera Cihaz ID (genelde 0)")
    parser.add_argument("--src2", type=int, default=1, help="2. Kamera Cihaz ID (genelde 1)")
    parser.add_argument("--width", type=int, default=320, help="Kamera Okuma Genişliği (FPS için 320 önerilir)")
    parser.add_argument("--height", type=int, default=240, help="Kamera Okuma Yüksekliği (FPS için 240 önerilir)")
    args = parser.parse_args()

    # Asenkron kamera okuyucuları başlatılır
    print(f"[{args.src1}] ID'li Kamera (1) baslatiliyor...")
    cam1 = CameraStream(src=args.src1, width=args.width, height=args.height).start()
    
    print(f"[{args.src2}] ID'li Kamera (2) baslatiliyor...")
    cam2 = CameraStream(src=args.src2, width=args.width, height=args.height).start()

    print(f"Dual-Cam Real-time basladi. Seçilen Mod: {args.mode}")
    print("Programı kapatmak için ekrana tıklayıp klavyeden 'q' tusuna basiniz.")

    # Isınma (kameraların acilmasi icin kisa bekleme)
    time.sleep(1.0)
    
    if cam1.frame is None and cam2.frame is None:
        print("HATA: Hicbir kameradan goruntu alinamadi. Cihaz ID'lerini veya USB baglantilarini kontrol edin.")
        cam1.stop()
        cam2.stop()
        return

    prev_time = time.time()

    while True:
        frame1 = cam1.read()
        frame2 = cam2.read()

        out1 = frame1
        out2 = frame2

        # Performans artırmak için FPS hesaplaması
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time

        # ---> Kamera 1 İşleme <---
        if frame1 is not None:
             out1 = run_pipeline(frame1, mode=args.mode)
        else:
             frame1 = create_blank(args.height, args.width)
             out1 = frame1

        # ---> Kamera 2 İşleme <---
        if frame2 is not None:
             out2 = run_pipeline(frame2, mode=args.mode)
        else:
             frame2 = create_blank(args.height, args.width)
             out2 = frame2

        # Ekrana dizilim hazırlığı (Raw sol, Enhanced Sağ)
        # Cam 1 Row => [Cam1 Raw] | [Cam1 Enhanced]
        row1 = cv2.hconcat([frame1, out1])
        # Cam 2 Row => [Cam2 Raw] | [Cam2 Enhanced]
        row2 = cv2.hconcat([frame2, out2])
        
        # Grid Birleştirme (Alt alta 2 satır)
        grid = cv2.vconcat([row1, row2])

        # Grid üzerine text (Bilgilendirmeler)
        text_color = (0, 255, 0)
        cv2.putText(grid, f"FPS: {fps:.1f} | Mod: {args.mode}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
        cv2.putText(grid, "Cam 1 (Raw)", (10, args.height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        cv2.putText(grid, "Cam 1 (Enhanced)", (args.width + 10, args.height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        
        cv2.putText(grid, "Cam 2 (Raw)", (10, args.height*2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        cv2.putText(grid, "Cam 2 (Enhanced)", (args.width + 10, args.height*2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        cv2.imshow("Raspberry/Jetson Dual-Cam Enhancement", grid)

        # q tuşuna basılıp basılmadığı kontrol edilir
        if cv2.waitKey(1) & 0xFF == ord('q'):
             break

    # Kapanış Temizliği
    cam1.stop()
    cam2.stop()
    cv2.destroyAllWindows()
    print("Sistem güvenle kapatıldı.")

if __name__ == "__main__":
    main()
