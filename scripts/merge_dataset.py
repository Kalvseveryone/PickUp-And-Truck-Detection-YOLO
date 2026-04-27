import os
import shutil
import yaml

# Konfigurasi Path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(BASE_DIR, 'datasets')
OUTPUT_DIR = os.path.join(BASE_DIR, 'dataset_merged')

# Konfigurasi Mapping Kelas
# Format: { 'nama_folder_dataset': { id_kelas_lama: id_kelas_baru_di_merged } }
# Tujuan akhir -> 0: truck, 1: pickup
CLASS_MAPPING = {
    'truck': {
        0: 0  # Di dataset truck, kelas 0 adalah 'truck'. Kita petakan ke 0.
    },
    'pickup': {
        10: 1, # Sebagian besar pickup di dataset ini dilabeli 'truck' (10) oleh pembuat aslinya. Kita ubah ke 'pickup' (1).
        4: 1,  # 'Two-section pickup truck' -> pickup
        1: 0,  # '6 wheel medium truck' -> truck
        9: 0   # 'tow truck' -> truck
        # Kelas lain di dataset pickup akan diabaikan (difilter keluar).
    }
}

NEW_CLASSES = ['truck', 'pickup']
SPLITS = ['train', 'valid', 'test']

def create_dirs():
    for split in SPLITS:
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, split, 'labels'), exist_ok=True)

def merge_datasets():
    create_dirs()
    
    total_images_copied = 0
    total_labels_processed = 0
    empty_labels = 0

    for dataset_name, mapping in CLASS_MAPPING.items():
        dataset_path = os.path.join(DATASETS_DIR, dataset_name)
        if not os.path.exists(dataset_path):
            print(f"Peringatan: Folder {dataset_path} tidak ditemukan. Melewati...")
            continue
            
        print(f"\nMemproses dataset: {dataset_name}...")
        
        for split in SPLITS:
            img_dir = os.path.join(dataset_path, split, 'images')
            lbl_dir = os.path.join(dataset_path, split, 'labels')
            
            if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
                continue
                
            images = os.listdir(img_dir)
            
            for img_name in images:
                # Cari file label yang sesuai
                lbl_name = os.path.splitext(img_name)[0] + '.txt'
                lbl_path = os.path.join(lbl_dir, lbl_name)
                
                if not os.path.exists(lbl_path):
                    continue
                
                # Baca label dan filter/remap
                with open(lbl_path, 'r') as f:
                    lines = f.readlines()
                    
                new_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    
                    class_id = int(parts[0])
                    if class_id in mapping:
                        new_class_id = mapping[class_id]
                        new_line = f"{new_class_id} {' '.join(parts[1:])}\n"
                        new_lines.append(new_line)
                
                # Jika setelah difilter labelnya kosong, kita bisa catat, 
                # tapi tetap copy gambarnya jika Anda ingin model belajar 'background' (negative samples).
                # Di sini kita akan copy image-nya jika ada setidaknya 1 label yang valid ATAU jika sebelumnya memang label kosong.
                if len(new_lines) == 0 and len(lines) > 0:
                    # Semua objek di gambar ini difilter keluar (bukan truck/pickup)
                    empty_labels += 1
                    continue # Skip gambar yang tidak ada truck/pickup-nya sama sekali agar lebih cepat. Bisa disesuaikan.
                elif len(new_lines) == 0 and len(lines) == 0:
                    empty_labels += 1
                
                # Copy image
                src_img = os.path.join(img_dir, img_name)
                dst_img = os.path.join(OUTPUT_DIR, split, 'images', f"{dataset_name}_{img_name}")
                shutil.copy(src_img, dst_img)
                
                # Write new label
                dst_lbl = os.path.join(OUTPUT_DIR, split, 'labels', f"{dataset_name}_{lbl_name}")
                with open(dst_lbl, 'w') as f:
                    f.writelines(new_lines)
                
                total_images_copied += 1
                total_labels_processed += len(new_lines)

    print(f"\nSelesai! {total_images_copied} gambar berhasil digabungkan.")
    print(f"Total Bounding Box: {total_labels_processed}")
    print(f"Gambar yang dilewati (tidak ada objek relevan/label kosong): {empty_labels}")
    
    # Generate data.yaml
    yaml_data = {
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': len(NEW_CLASSES),
        'names': NEW_CLASSES
    }
    
    yaml_path = os.path.join(OUTPUT_DIR, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)
    
    print(f"File data.yaml berhasil dibuat di {yaml_path}")

if __name__ == '__main__':
    merge_datasets()
