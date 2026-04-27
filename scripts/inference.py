import sys
sys.path.insert(0, r"D:\pytorch_env")
import os
import cv2
from ultralytics import YOLO

def run_inference(source_path):
    # Path konfigurasi
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    RUNS_DIR = os.path.join(BASE_DIR, 'runs')
    
    # Cari folder hasil training terbaru
    model_dir = None
    if os.path.exists(RUNS_DIR):
        folders = [f for f in os.listdir(RUNS_DIR) if f.startswith('truck_pickup_detector')]
        if folders:
            # Urutkan berdasarkan waktu modifikasi terbaru
            folders.sort(key=lambda x: os.path.getmtime(os.path.join(RUNS_DIR, x)), reverse=True)
            model_dir = folders[0]
            
    if not model_dir:
        print("Error: Belum ada model yang di-training di folder runs/")
        return
        
    MODEL_PATH = os.path.join(RUNS_DIR, model_dir, 'weights', 'best.pt')

    # Load model terlatih
    print(f"Loading model dari {MODEL_PATH}...")
    model = YOLO(MODEL_PATH)

    # Dictionary warna untuk bounding box (B, G, R)
    # Truck: Merah, Pickup: Biru
    COLORS = {
        0: (0, 0, 255),  # Truck = Red
        1: (255, 0, 0)   # Pickup = Blue
    }
    
    print(f"Memproses sumber file: {source_path}")
    
    # Deteksi jika file adalah video atau gambar
    is_video = source_path.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
    
    if is_video:
        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            print("Gagal membuka video!")
            return
            
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
                
            # Lakukan prediksi
            results = model.predict(frame, conf=0.5, verbose=False)
            
            # Ekstrak hasil dan visualisasi manual dengan OpenCV
            annotated_frame = frame.copy()
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                    cls = int(box.cls[0].item())
                    conf = box.conf[0].item()
                    
                    class_name = model.names[cls]
                    color = COLORS.get(cls, (0, 255, 0)) # Default green
                    
                    # Gambar Bounding Box
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Tambahkan Label Text
                    label = f"{class_name} {conf:.2f}"
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                    cv2.rectangle(annotated_frame, (x1, y1 - 20), (x1 + w, y1), color, -1)
                    cv2.putText(annotated_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow("Inference - Truck & Pickup Detection", annotated_frame)
            
            # Tekan 'q' untuk keluar
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()
        
    else:
        # File berupa gambar
        frame = cv2.imread(source_path)
        if frame is None:
            print("Gagal membuka gambar!")
            return
            
        results = model.predict(frame, conf=0.5)
        
        annotated_frame = frame.copy()
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                cls = int(box.cls[0].item())
                conf = box.conf[0].item()
                
                class_name = model.names[cls]
                color = COLORS.get(cls, (0, 255, 0))
                
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                label = f"{class_name} {conf:.2f}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(annotated_frame, (x1, y1 - 20), (x1 + w, y1), color, -1)
                cv2.putText(annotated_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Inference - Truck & Pickup Detection", annotated_frame)
        print("Tekan tombol apapun pada jendela gambar untuk keluar.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == '__main__':
    import random
    
    print("="*50)
    print(" PENGUJIAN MODEL DETEKSI TRUCK & PICKUP ")
    print("="*50)
    print("Pilih opsi pengujian:")
    print("1. Gunakan gambar acak dari dataset testing")
    print("2. Input gambar/video sendiri secara manual")
    
    pilihan = input("\nMasukkan pilihan (1/2): ").strip()
    
    if pilihan == '1':
        print("\nMencari gambar test acak dari dataset...")
        BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        test_dir = os.path.join(BASE_DIR, 'dataset_merged', 'test', 'images')
        
        if os.path.exists(test_dir) and len(os.listdir(test_dir)) > 0:
            images = os.listdir(test_dir)
            random_image = random.choice(images)
            test_media = os.path.join(test_dir, random_image)
            print(f"Menjalankan inferensi pada: {random_image}")
            run_inference(test_media)
        else:
            print("Error: Tidak ada gambar di folder testing dataset Anda.")
            
    elif pilihan == '2':
        print("\nSilakan masukkan path/lokasi file gambar atau video Anda.")
        print("(Tips: Anda bisa melakukan drag-and-drop file gambar dari File Explorer ke terminal ini)")
        
        user_input = input("Path file: ").strip()
        
        # Menghapus tanda kutip jika user drag & drop file di terminal
        if user_input.startswith('"') and user_input.endswith('"'):
            user_input = user_input[1:-1]
        if user_input.startswith("'") and user_input.endswith("'"):
            user_input = user_input[1:-1]
            
        if os.path.exists(user_input):
            run_inference(user_input)
        else:
            print(f"\nError: File tidak ditemukan di lokasi: {user_input}")
            print("Pastikan path yang Anda masukkan sudah benar.")
    else:
        print("Pilihan tidak valid. Harap masukkan angka 1 atau 2.")
