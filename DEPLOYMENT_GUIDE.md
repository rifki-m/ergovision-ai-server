# ErgoVision AI — Panduan Deployment Server (Oracle VirtualBox + Ubuntu)

Aplikasi server pemantauan postur duduk lateral berbasis **YOLOv5s (`small640.pt`)** dan **FastAPI** untuk tema *Smart Home/Building (Smart Workspace)*.

---

## 1. Persiapan di Laptop (Push ke GitHub)

Dari folder `ergovision-server/`:

```bash
git init
git add .
git commit -m "Initial commit: ErgoVision AI Ubuntu Server"
git branch -M main
git remote add origin https://github.com/rifki-m/ergovision-ai-server.git
git push -u origin main
```

### Catatan jika Repo di-set **Private**
GitHub tidak lagi menerima password akun saat `git clone`. Agar aman di komputer lab:
1. Buka **GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
2. Pilih **Only select repositories** → pilih repo ini saja.
3. Pada **Repository permissions**, set **Contents: Read-only**.
4. Salin token (`github_pat_...`) — cukup pakai saat `git clone` di lab, lalu **hapus (Revoke)** token setelah demo selesai.

---

## 2. Pengaturan Jaringan Oracle VirtualBox (Komputer Lab)

Agar browser di Windows komputer lab bisa membuka server Ubuntu di dalam VirtualBox:

1. Di Oracle VirtualBox, pilih VM Ubuntu → **Settings → Network → Adapter 1**.
2. Pastikan **Attached to: NAT** (VM otomatis dapat internet dari komputer lab).
3. Klik **Advanced → Port Forwarding**, tambahkan 1 aturan:
   - **Name:** `ergovision`
   - **Protocol:** `TCP`
   - **Host IP:** *(kosongkan atau `127.0.0.1`)*
   - **Host Port:** `8000`
   - **Guest IP:** *(kosongkan)*
   - **Guest Port:** `8000`
4. Klik **OK**.

---

## 3. Setup Server di Dalam Ubuntu VM (Komputer Lab)

Buka terminal Ubuntu di dalam VirtualBox, lalu jalankan:

```bash
# 1. Pastikan git terpasang
sudo apt-get update && sudo apt-get install -y git

# 2. Clone repo (masukkan username rifki-m & token PAT sebagai password)
git clone https://github.com/rifki-m/ergovision-ai-server.git
cd ergovision-ai-server

# 3. Jalankan instalasi otomatis (PyTorch CPU, YOLOv5, FastAPI, ffmpeg)
bash setup.sh

# 4. Jalankan server
./run.sh
```

---

## 4. Cara Demo di Komputer Lab

1. Buka browser (Chrome/Edge) di Windows komputer lab (atau di dalam Ubuntu).
2. Akses **`http://localhost:8000`**.
3. Pastikan lencana di pojok kanan atas berwarna hijau: **`ONLINE • YOLOv5s (CPU)`**.
4. Klik **"Jalankan Video Demo Bawaan"** (atau upload video MP4 sudut samping), lalu tunggu ±15–25 detik.
5. Tunjukkan kepada dosen:
   - Status alert postur buruk otomatis (`>= 2 detik`).
   - Video hasil deteksi dengan kotak bounding box `sitting_good` / `sitting_bad`.
   - Grafik timeline confidence & latensi CPU.
   - Toggle **CLAHE** (antisipasi cahaya rendah / CCTV).
   - Dokumentasi REST API otomatis di **`http://localhost:8000/docs`**.

---

## 5. Troubleshooting Singkat

- **`setup.sh` error `\r`: command not found** → jalankan `sed -i 's/\r$//' setup.sh run.sh && bash setup.sh`.
- **Port 8000 tidak bisa dibuka dari Windows host** → cek kembali Port Forwarding VirtualBox (`Host 8000 → Guest 8000`), atau cek firewall Ubuntu: `sudo ufw allow 8000/tcp`.
- **Video tidak berputar di browser** → pastikan `ffmpeg` terinstal (`ffmpeg -version`). File MP4 tetap bisa diunduh lewat tombol **Unduh Video MP4**.
