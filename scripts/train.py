import sys
sys.path.insert(0, r"D:\pytorch_env")
import os
from ultralytics import YOLO

def train_model():
    # Path konfigurasi
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_YAML = os.path.join(BASE_DIR, 'dataset_merged', 'data.yaml')
    
    # Validasi dataset
    if not os.path.exists(DATA_YAML):
        print(f"Error: {DATA_YAML} tidak ditemukan!")
        print("Silakan jalankan merge_dataset.py terlebih dahulu.")
        return

    print("=== Memulai Pipeline Training YOLOv8 ===")
    
    # Inisialisasi model (gunakan YOLOv8 nano untuk training yang cepat & ringan)
    # Anda bisa menggantinya dengan yolov8s.pt, yolov8m.pt, dll.
    model = YOLO('yolov8n.pt') 

    # Parameter Training yang mudah disesuaikan
    epochs = 100 # Diubah dari 100 menjadi 20 agar lebih cepat selesai
    batch_size = 16
    imgsz = 640
    patience = 20   # Early stopping jika model tidak membaik selama 20 epochs

    # Memulai training
    # Ultralytics otomatis menangani evaluasi (mAP, precision, recall) pada validasi set.
    results = model.train(
        data=DATA_YAML,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        patience=patience,
        name='truck_pickup_detector', # Nama folder hasil di runs/detect/
        augment=True, # Otomatis menerapkan augmentasi data bawaan YOLOv8
        project=os.path.join(BASE_DIR, 'runs')
    )
    
    print("\n=== Training Selesai ===")
    print("Hasil model tersimpan di direktori 'runs/truck_pickup_detector'")

if __name__ == '__main__':
    train_model()
