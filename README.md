# PickUp And Truck Detection YOLOv8 🚛🛻

Proyek ini adalah implementasi *Computer Vision* menggunakan algoritma cerdas **YOLOv8** untuk mendeteksi dua kelas kendaraan spesifik: **Truck** (Truk) dan **Pickup** (Mobil Pikap).

Proyek ini dirancang agar mudah digunakan dari awal hingga akhir, mulai dari tahapan pembersihan & penggabungan dataset mentah, pelatihan model (*training*), hingga pengujian secara interaktif (*inference*).

---

## 🛠️ Persyaratan Sistem (*Prerequisites*)

Pastikan komputer Anda sudah terinstal perangkat lunak berikut:
- **Python 3.8** atau yang lebih baru.
- (Opsional namun sangat disarankan) **NVIDIA GPU** dengan memori memadai untuk mempercepat waktu *training*.

## 📦 Panduan Instalasi

Buka terminal/CMD Anda, lalu jalankan perintah berikut untuk menginstal seluruh *library* yang dibutuhkan:

```bash
pip install ultralytics opencv-python pandas pyyaml
```

> **🔥 Catatan Khusus Pengguna GPU NVIDIA (CUDA):**  
> Jika Anda memiliki GPU NVIDIA dan ingin proses *training* berjalan puluhan kali lipat lebih cepat, Anda **WAJIB** menginstal PyTorch versi CUDA. Jalankan perintah ini (sesuaikan dengan versi CUDA Anda, contoh di bawah menggunakan CUDA 11.8):
> ```bash
> pip uninstall -y torch torchvision torchaudio
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
> ```

---

## 📂 Struktur Direktori (*Penting!*)

Sebelum Anda bisa mulai menjalankan program, Anda wajib menyiapkan file dataset mentahnya di dalam folder bernama `datasets` di direktori utama proyek ini dengan hierarki berikut:

```text
PickUp-And-Truck-Detection-YOLO/
│
├── datasets/                   <-- (BUAT FOLDER INI SECARA MANUAL)
│   ├── pickup/                 <-- (Berisi dataset mentah YOLO khusus pickup)
│   │   ├── train/
│   │   ├── valid/
│   │   ├── test/
│   │   └── data.yaml
│   │
│   └── truck/                  <-- (Berisi dataset mentah YOLO khusus truck)
│       ├── train/
│       ├── valid/
│       ├── test/
│       └── data.yaml
│
└── scripts/
    ├── merge_dataset.py
    ├── train.py
    └── inference.py
```
*(Ingat: Folder `datasets` ini disembunyikan oleh `.gitignore` sehingga Anda harus memindahkan dataset Anda sendiri ke sini)*.

---

## 🚀 Cara Menjalankan Program (Berurutan)

Anda wajib menjalankan skrip di bawah ini secara **berurutan**:

### 1. Gabungkan Dataset (`merge_dataset.py`)
Skrip ini akan mengambil gambar dan label mentah dari folder `datasets/pickup` dan `datasets/truck`. Skrip ini sangat cerdas karena akan **menyaring label kosong**, menamai ulang nomor ID kelas dari pembuat aslinya menjadi format standar kita (0 = *truck*, 1 = *pickup*), dan menyatukannya ke dalam folder baru `dataset_merged`.

```bash
python scripts/merge_dataset.py
```

### 2. Latih Model / Training (`train.py`)
Setelah `dataset_merged` siap, Anda bisa melatih "otak" AI-nya.
Secara default, parameter sudah disetel di `epochs=100` dan `batch_size=16` menggunakan model terkecil yang cepat (`yolov8n.pt`). Jika Anda tidak punya GPU, sangat disarankan untuk menurunkan `epochs` menjadi 20.

```bash
python scripts/train.py
```
*Hasil model terbaik Anda akan otomatis disimpan di folder: `runs/truck_pickup_detector/weights/best.pt`*

### 3. Uji Coba Model / Inference (`inference.py`)
Setelah model dilatih, saatnya melihat hasilnya!
Skrip ini sudah dilengkapi dengan menu interaktif. Anda bebas memilih untuk membiarkan komputer mencoba menebak secara acak menggunakan gambar dari dataset, **ATAU** Anda dapat memasukkan gambar/video milik Anda sendiri.

```bash
python scripts/inference.py
```
*(Saat program meminta gambar, Anda cukup melakukan **Drag-and-Drop** foto/video yang ada di laptop Anda ke jendela terminal, lalu tekan Enter!)*

---

## 🌟 Fitur Unggulan Kode Ini
- **Auto-Fix Class Mapping:** Otomatis memperbaiki kesalahan ID kelas dari pembuat dataset asal Roboflow.
- **Early Stopping:** Training akan otomatis berhenti jika model menyadari bahwa kepintarannya sudah tidak bisa ditingkatkan lagi (mencegah *Overfitting* dan hemat waktu).
- **Auto-Search Latest Model:** Skrip Inference tidak akan salah ambil model lama. Skrip selalu dijamin mencari folder `runs/` yang umurnya paling baru.
- **Interactive Menu:** Pengujian model sangat ramah pemula dengan UI input di terminal.

Dibuat dengan ❤️ untuk proyek Deteksi Computer Vision.
