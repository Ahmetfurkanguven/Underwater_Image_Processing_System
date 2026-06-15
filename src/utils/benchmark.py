import time
import cv2
import os
import pandas as pd
import numpy as np
from src.utils.io import load_image, ensure_dir
# auto_optimize içindeki v8 pipeline fonksiyonunu çağırıyoruz
# Not: Fonksiyon adınızın optimized_pipeline olduğunu varsayıyorum (PDF Analiz syf 7)
from src.pipeline.auto_optimize import optimized_pipeline 

def run_benchmark(image_path, num_runs=10, output_csv="results/benchmark_results.csv"):
    """
    Belirtilen görüntü üzerinde pipeline'ı defalarca çalıştırıp 
    ortalama işlem süresini ve FPS değerini hesaplar.
    """
    
    # 1. Görüntüyü Yükle
    if not os.path.exists(image_path):
        print(f"Hata: Görüntü bulunamadı -> {image_path}")
        return

    # Orijinal boyutta yükle
    img = load_image(image_path)
    h, w, _ = img.shape
    resolution = f"{w}x{h}"
    
    print(f"--- Benchmark Başlatılıyor ---")
    print(f"Görüntü: {image_path}")
    print(f"Çözünürlük: {resolution}")
    print(f"Tekrar Sayısı: {num_runs}")
    print("-" * 30)

    times = []

    # 2. Isınma Turu (Warm-up)
    # İlk çalıştırma genelde kütüphane yüklemeleri nedeniyle yavaş olur, ortalamaya katmayız.
    print("Sistem ısınıyor (Warm-up)...")
    _ = optimized_pipeline(img) 

    # 3. Test Döngüsü
    print("Ölçüm yapılıyor...")
    for i in range(num_runs):
        start_time = time.time()
        
        # Pipeline'ı çalıştır (v8)
        _ = optimized_pipeline(img)
        
        end_time = time.time()
        duration = (end_time - start_time) * 1000 # milisaniye cinsinden
        times.append(duration)
        print(f"Run {i+1}/{num_runs}: {duration:.2f} ms")

    # 4. İstatistikler
    avg_time = np.mean(times)
    min_time = np.min(times)
    max_time = np.max(times)
    fps = 1000 / avg_time if avg_time > 0 else 0

    print("-" * 30)
    print(f"Ortalama Süre: {avg_time:.2f} ms")
    print(f"FPS: {fps:.2f}")
    
    # 5. Sonuçları Kaydetme (CSV)
    ensure_dir("results")
    
    results = {
        "Image": [os.path.basename(image_path)],
        "Resolution": [resolution],
        "Device": ["PC/RTX3050Ti"], # Jetson'da çalıştırırken burayı değiştirirsiniz
        "Avg_Time_ms": [round(avg_time, 2)],
        "FPS": [round(fps, 2)],
        "Runs": [num_runs]
    }
    
    df = pd.DataFrame(results)
    
    # Dosya varsa üstüne ekle (append), yoksa yeni oluştur
    if os.path.exists(output_csv):
        df.to_csv(output_csv, mode='a', header=False, index=False)
    else:
        df.to_csv(output_csv, index=False)
        
    print(f"Sonuçlar {output_csv} dosyasına kaydedildi.")

if __name__ == "__main__":
    # Test edilecek örnek bir görüntü yolu
    # PDF'deki yapıya göre örnek bir yol:
    test_img = "data/UIEB/raw/100_img_.png" 
    
    run_benchmark(test_img, num_runs=20)