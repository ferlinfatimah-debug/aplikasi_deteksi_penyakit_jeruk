# CitraCare

Aplikasi web Python untuk membantu pengamatan **buah jeruk utuh**. Foto diproses secara lokal memakai fitur visual MobileNet, classifier SVM yang dilatih dari foto jeruk, serta model vision-language zero-shot pralatih untuk perkiraan jenis buah. Anda tidak perlu mengumpulkan atau memberi label foto. Hasil model dapat keliru dan bukan diagnosis penyakit. Periksa buah dan pohon secara langsung atau konsultasikan dengan ahli.

## Menjalankan aplikasi

Gunakan Python 3.10 atau lebih baru. Dari folder proyek di PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Jika aktivasi skrip dibatasi kebijakan PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Membuka aplikasi di ponsel pada Wi-Fi yang sama

Jalankan server dari folder proyek di komputer:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address ALAMAT-IP-KOMPUTER --server.port 8502
```

Ganti `ALAMAT-IP-KOMPUTER` dengan alamat IPv4 Wi-Fi komputer yang terlihat dari `ipconfig` (contoh: `192.168.1.10`). Jika memakai Python yang sudah aktif, ganti `.\.venv\Scripts\python.exe` dengan `python`. Setelah server berjalan, buka `http://ALAMAT-IP-KOMPUTER:8502` di browser ponsel. Komputer dan ponsel harus terhubung ke Wi-Fi yang sama dan komputer harus tetap menyala. Jika Windows meminta izin firewall, izinkan hanya pada jaringan privat yang dipercaya. Server diikat ke alamat Wi-Fi tersebut, bukan semua antarmuka jaringan.

Tampilan menyesuaikan layar kecil dan navigasi berpindah ke bagian bawah. Foto dan analisis dikirim/dijalankan di komputer yang menjadi server; aplikasi ini bukan APK dan tidak berjalan mandiri saat komputer mati. Pada ponsel, gunakan sumber foto **Kamera** lalu pilih Kamera dari pemilih foto perangkat, atau pilih **Pilih foto** untuk mengambil/memilih gambar. Kedua cara menggunakan pengunggah file browser agar tidak bergantung pada widget kamera langsung yang dapat gagal pada sebagian browser ponsel. Jangan gunakan jaringan publik atau membuka port ini ke internet.

## Membuka aplikasi dari internet dengan Cloudflare Tunnel

Untuk akses publik sementara, buka dua jendela PowerShell di folder proyek. Di jendela pertama, jalankan aplikasi hanya pada komputer lokal:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502 --server.headless true --browser.gatherUsageStats false
```

Di jendela kedua, jalankan tunnel:

```powershell
cloudflared tunnel --url http://127.0.0.1:8502 --no-autoupdate
```

Buka URL `https://....trycloudflare.com` yang muncul di jendela kedua pada ponsel atau bagikan kepada pengguna yang dituju. Instal Cloudflare Tunnel (`cloudflared`) terlebih dahulu bila perintah tersebut belum tersedia. Hentikan kedua proses dengan `Ctrl+C` setelah selesai. URL quick tunnel bersifat sementara dan biasanya berubah ketika tunnel dijalankan lagi; komputer dan koneksi internet harus terus aktif. Server Streamlit tetap terikat ke `127.0.0.1`, bukan langsung dibuka pada jaringan publik.

Tunnel ini membuat aplikasi dapat dijangkau dari internet oleh siapa pun yang memperoleh URL. Halaman akun aplikasi tetap meminta login, tetapi pendaftaran akun terbuka. Jangan bagikan URL secara publik jika tidak menginginkan akses umum. Foto yang diunggah diproses di komputer host; akun dan riwayat disimpan di database lokal komputer tersebut. Untuk layanan permanen atau banyak pengguna, gunakan hosting yang dikelola dan database persisten, bukan quick tunnel.

## Model analisis lokal

Analisis foto tidak memerlukan API key. Aplikasi memuat classifier kondisi dan embedding contoh train berlabel dari `models/citrus_mobilenet_svm.joblib`, jaringan fitur dari `models/mobilenetv2-12.onnx`, serta label ImageNet dari `models/imagenet_synset.txt`. Pastikan ketiga file tersebut tersedia saat menjalankan aplikasi. Jenis buah diperkirakan menggunakan model zero-shot `Xenova/clip-vit-base-patch32` yang diunduh sekali dari Hugging Face pada penggunaan pertama; unduhan awal memerlukan koneksi internet dan disimpan di cache lokal. Setelah tersedia, inferensi foto berjalan secara lokal tanpa mengirim foto ke Hugging Face, OpenAI, atau layanan AI lain. Copilot di VS Code membantu pengembangan, tetapi bukan backend AI yang dipanggil saat CitraCare digunakan.

Model zero-shot membandingkan foto dengan deskripsi teks kategori jeruk manis, jeruk nipis, lemon, mandarin/keprok, pomelo, buah lain, dan bukan buah. Aplikasi menampilkan hingga tiga kandidat jenis buah tanpa skor persentase. Untuk kondisi, aplikasi mengekstrak fitur MobileNet dari foto dan mencari tetangga cosine paling mirip di contoh train berlabel yang disimpan bersama model; classifier SVM terpilih tetap menentukan kelas utama, karena uji pada foto test terdeduplikasi menunjukkan pencarian tetangga murni lebih lemah. Kamera dan unggahan memakai alur yang sama. Aplikasi menampilkan label kelas contoh yang paling mirip sebagai pembanding, bukan bukti diagnosis. Jika kelas SVM terdekatnya `healthy`, aplikasi menampilkan “Belum dapat dipastikan dari foto” dan memperingatkan bahwa penyakit tetap dapat terlewat. Lima kelas tidak mencakup semua kondisi, termasuk pembusukan; model selalu dapat memilih kelas yang salah. Pemeriksaan penyakit dari satu foto sangat terbatas; penyakit seperti CVPD/citrus greening memerlukan pemeriksaan tanaman atau laboratorium.

Hasil kondisi juga menampilkan **skor prediksi kondisi** dari probabilitas kelas SVM. Skor ini adalah nilai model untuk kelas yang dipilih, bukan akurasi yang diukur pada foto pengguna atau kepastian diagnosis. Akurasi evaluasi dataset yang dilaporkan di bawah adalah hasil agregat foto test, bukan akurasi untuk setiap foto baru.

## Hosting di Streamlit Community Cloud

Untuk menyimpan akun dan riwayat secara persisten di hosting, aplikasi dapat memakai PostgreSQL eksternal. SQLite tetap digunakan otomatis untuk pemakaian lokal.

1. Buat project PostgreSQL di Supabase dan salin connection string dari menu **Connect**. Gunakan connection string yang sesuai untuk aplikasi eksternal, aktifkan SSL (`sslmode=require`), dan URL-encode karakter khusus pada kata sandi jika diperlukan.
2. Buat repository GitHub untuk proyek ini dan unggah source serta tiga file model yang disebutkan di atas agar analisis tersedia saat deployment. Jangan unggah `.venv`, `data/`, `Fruits/`, atau `dataset/`.
3. Buka Streamlit Community Cloud, pilih **Create app**, hubungkan repository, pilih branch, dan set **Main file path** ke `app.py`.
4. Pada **Advanced settings → Secrets**, tambahkan connection string Supabase:

   ```toml
   [database]
   url = "postgresql://USER:PASSWORD@HOST:PORT/DATABASE?sslmode=require"
   ```

   Ganti nilai contoh dengan connection string project Anda. Jangan simpan connection string atau kata sandi database ke repository. API key untuk analisis foto tidak diperlukan.

5. Deploy aplikasi. Saat pertama dijalankan, CitraCare membuat tabel PostgreSQL yang diperlukan secara otomatis. Akun dan riwayat baru tersimpan di database tersebut; data dari SQLite lokal tidak dipindahkan otomatis.

Hosting gratis Streamlit Community Cloud tidak menyediakan penyimpanan lokal permanen. Karena itu, jangan gunakan SQLite lokal untuk akun atau riwayat pada deployment ini; konfigurasi Supabase di atas diperlukan agar data aplikasi tetap tersimpan.

## Alur aplikasi — 18 langkah

1. Buka aplikasi dan lihat identitas CitraCare.
2. Pilih **Buat akun** atau **Masuk**.
3. Gunakan nama pengguna 3–32 karakter (huruf/angka, titik, garis bawah, atau hubung) dan kata sandi minimal 10 karakter.
4. Saat mendaftar, konfirmasi kata sandi; aplikasi menyimpan hash PBKDF2 bersalt, bukan kata sandi asli.
5. Masuk dengan akun terdaftar; semua fitur memerlukan login.
6. Beranda menampilkan pintasan pengamatan dan catatan yang tersimpan.
7. Buka **Periksa buah**; tidak perlu mengumpulkan atau melabeli dataset.
8. Pilih **Pilih foto** atau **Kamera** jika didukung perangkat/browser.
9. Ambil foto satu buah jeruk, dekatkan hingga mengisi sebagian besar bingkai, fokuskan kulit buah, dan gunakan cahaya merata tanpa bayangan tajam.
10. Aplikasi memvalidasi format, ukuran, dan keterbacaan foto.
11. Tinjau pratinjau gambar.
12. Pilih tombol analisis pada halaman **Periksa buah**; jika ini penggunaan pertama, aplikasi mengunduh model pengenal buah satu kali, lalu memproses foto secara lokal.
13. Aplikasi menampilkan hasil kelas kondisi yang dipilih model langsung dari foto kamera atau unggahan, serta kategori buah yang dikenali model.
14. Baca hasil kelas, contoh berlabel terdekat dari dataset, dan saran pemeriksaan lanjutan.
15. Ingat bahwa hasil prediksi bukan diagnosis pasti.
16. Simpan ringkasan ke riwayat akun bila diinginkan; foto asli tidak ikut disimpan.
17. Buka **Riwayat**, **Kenali gejala**, **Tips kebun**, atau **Profil** sesuai kebutuhan.
18. Pilih **Keluar** untuk mengakhiri sesi dan kembali ke halaman login.

## Cara kerja dan keterbatasan

Halaman pemeriksaan menjalankan MobileNet secara lokal. Fitur dari foto dibandingkan dengan embedding gambar berlabel di data train memakai cosine similarity; aplikasi menampilkan nama file dan label sampai tiga contoh terdekat. SVM terpilih dari validation menentukan kelas utama, sebab pencarian tetangga murni menghasilkan akurasi test lebih rendah pada dataset ini. Nilai cosine mentah dipetakan ke rentang indeks tampilan 70–90 sesuai format antarmuka. **Indeks tampilan ini dinormalisasi dan bukan persentase kecocokan mentah, probabilitas terkalibrasi, akurasi foto, kepastian diagnosis, atau tingkat keparahan.** Model tidak mempunyai kelas “tidak dikenal” dan kelas pembusukan belum tersedia. Model CLIP zero-shot memperkirakan kategori buah dari teks dan bisa salah, bukan pengenal varietas khusus.

Hasil dapat dipengaruhi bayangan, pantulan cahaya, latar belakang, kematangan, fokus, atau bagian buah yang tertutup. Model tidak dapat memastikan penyakit sistemik seperti CVPD hanya dari satu buah; periksa beberapa buah dan pohon serta konsultasikan dengan penyuluh atau laboratorium sebelum memutuskan tindakan.

Model aktif dilatih ulang setelah salinan foto identik dibuang dari salinan sementara dataset dan pemeriksaan duplikasi lintas split dijalankan tanpa bypass. Pada 69 foto test unik, SVM memiliki akurasi **95,7% (66 dari 69)** dan recall bercak hitam **84,6% (11 dari 13)**; pencarian tetangga murni hanya mencapai **87,0%**, sehingga ditampilkan sebagai pembanding dan tidak menggantikan prediksi utama. Kelas kudis hanya memiliki 4 foto test, data label belum diverifikasi ahli, dan foto kamera HP belum diuji. Angka dataset bukan jaminan akurasi lapangan. Dataset asli tidak diubah; rincian ada di `models/training_summary.json`.

## Menyiapkan dataset untuk varietas dan penyakit

Mengenali varietas dan memprediksi penyakit adalah dua tugas berbeda. Siapkan dua dataset dengan label kelas yang terpisah. Contoh berikut memakai varietas jeruk yang memang ingin didukung; tambahkan atau ganti nama folder sesuai cakupan dataset. `bukan_jeruk` berisi foto objek non-jeruk agar model varietas memiliki contoh negatif.

```text
Dataset jeruk/
├── varietas/
│   ├── train/
│   │   ├── jeruk_manis/
│   │   ├── jeruk_nipis/
│   │   ├── lemon/
│   │   ├── mandarin/
│   │   ├── grapefruit/
│   │   └── bukan_jeruk/
│   ├── validation/
│   │   └── <folder kelas yang sama dengan train>/
│   └── test/
│       └── <folder kelas yang sama dengan train>/
└── penyakit/
    ├── train/
    │   ├── healthy/
    │   ├── canker/
    │   ├── black_spot/
    │   ├── greening/
    │   └── scab/
    ├── validation/
    │   └── <folder kelas yang sama dengan train>/
    └── test/
        └── <folder kelas yang sama dengan train>/
```

Setiap foto harus masuk ke satu folder label yang benar pada masing-masing tugas. Untuk dataset penyakit, sertakan berbagai varietas jeruk pada setiap kelas penyakit yang relevan; jangan biarkan satu varietas hanya muncul pada satu kelas. Gunakan foto yang beragam dari kebun, pohon, buah, perangkat, pencahayaan, dan latar berbeda. Pisahkan foto berdasarkan pohon/kebun atau sumber pengambilan sebelum membuat split, dan jangan menaruh foto yang sama atau hampir sama pada split berbeda. Empat foto per kelas hanyalah batas minimum teknis trainer, bukan jumlah yang cukup untuk menjamin prediksi akurat.

Trainer dapat mengevaluasi kedua dataset secara terpisah:

```powershell
python train_model.py --data-root "Dataset jeruk\varietas" --model-dir "models\varietas"
python train_model.py --data-root "Dataset jeruk\penyakit" --model-dir "models\penyakit"
```

Model pengenal objek yang disertakan tidak menggantikan model varietas khusus. Jika diperlukan pengenalan varietas atau kinerja terukur untuk kondisi tertentu, siapkan dataset berlabel dan evaluasi terpisah pada foto lapangan.

## Melatih classifier kondisi foto

`train_model.py` mengekstrak fitur MobileNet dari setiap gambar lalu memilih classifier SVM dengan memaksimalkan recall terendah di antara kelas pada validation; macro-F1 menjadi pemecah nilai seri. Dengan demikian, akurasi total yang tinggi tidak dapat menyembunyikan kelas penyakit yang terlewat. Skrip menerima folder kelas langsung seperti `buah jeruk` dan membagi fotonya otomatis ke train, validation, dan test dengan rasio kira-kira 70/15/15. File sumber tidak dipindahkan. Folder kelas yang didukung mencakup `healthy`/`sehat`, `canker`, `black_spot`/`Black spot`, `greening`, dan `scab`. Minimal 4 foto per kelas diperlukan:

Di aplikasi, kelas `healthy` ditampilkan sebagai “Belum dapat dipastikan dari foto”, bukan sebagai kesimpulan bahwa buah sehat. Aplikasi memberi peringatan bahwa penyakit tetap dapat terlewat dan menampilkan dua kelas penyakit lain yang dibandingkan model. Jika kemiripan cosine mentah foto terdekat di bawah 70%, aplikasi menyarankan foto ulang; indeks tampilan 70–90 tetap bukan akurasi pada foto tersebut atau diagnosis.

Setelah duplikat persis dihapus dari salinan sementara dan pemeriksaan split dijalankan tanpa bypass, recall test: sehat **100% (26 foto)**, kanker **91,7% (12)**, bercak hitam **84,6% (13)**, greening **100% (14)**, dan kudis **100% (4)**. Recall validation bercak hitam **75% (12)**; kelas kudis hanya memiliki **1 foto validation**. Jumlah kecil, terutama untuk kudis, dan label yang belum dikonfirmasi ahli membuat metrik ini tidak cukup untuk menyatakan akurasi lapangan. Menurunkan ambang agar lebih banyak penyakit terdeteksi juga dapat meningkatkan salah klasifikasi; skrip melaporkan recall per kelas dan tidak mengubah ambang secara manual.

Untuk menambah contoh terverifikasi tanpa mengubah validation/test yang ada, letakkan foto baru di subfolder kelas dalam satu folder tambahan:

```text
Dataset tambahan penyakit/
├── healthy/
├── canker/
├── black_spot/
├── greening/
└── scab/
```

Masukkan foto hanya ke kelas yang labelnya telah dipastikan; folder kelas boleh tidak berisi foto jika belum ada tambahan untuk kelas itu. Jalankan training ke folder kandidat agar model aktif tidak tertimpa:

```powershell
python train_model.py --data-root "Dataset buah jeruk" --extra-train-dir "Dataset tambahan penyakit" --model-dir "models\citrus_recall_candidate"
```

Foto tambahan hanya dipakai untuk training. Validation dipakai memilih model dan melaporkan recall setiap kelas; test tetap untuk evaluasi akhir. Jangan menaruh salinan atau foto sangat mirip dari gambar validation/test pada folder tambahan. Target recall 70% harus tercapai di validation dan dikonfirmasi di test sebelum model kandidat menggantikan model aplikasi.

```text
buah jeruk/
├── Black spot/
├── Canker/
├── Greening/
├── healthy/
└── Scab/
```

Untuk folder yang sudah dipisah manual, struktur alternatif berikut tetap didukung:

```text
dataset/
├── train/
│   ├── sehat/
│   ├── canker/
│   ├── black_spot/
│   ├── greening/
│   └── scab/
├── validation/
│   └── <folder kelas yang sama dengan train>/
└── test/
    └── <folder kelas yang sama dengan train>/
```

Simpan foto pada subfolder kelas yang sesuai. Nama kelas dibaca dari nama folder; folder kosong atau kelas yang tidak konsisten antar-split akan menghasilkan pesan kesalahan. Nama `sehat` dinormalisasi menjadi label `healthy`. Untuk folder kelas langsung, gambar identik atau sangat mirip dikelompokkan dalam split yang sama; gambar serupa dengan label kelas berbeda menyebabkan training berhenti agar label bisa diperiksa. Untuk split manual, skrip menolak gambar identik atau sangat mirip lintas split. Opsi `--allow-cross-class-near-duplicates` dapat melewati pemeriksaan tersebut, tetapi berisiko membocorkan gambar serupa antara train, validation, dan test sehingga skor kurang tepercaya. Parameter dipilih menggunakan validation, lalu test hanya digunakan untuk evaluasi akhir. Pembagian otomatis acak tidak dapat mengenali foto dari buah atau pohon yang sama; jika identitas sumber diketahui, pisahkan berdasarkan buah/pohon untuk mencegah kebocoran data dan periksa label yang meragukan.

Sebelum mempercayai hasil evaluasi, periksa kesamaan sumber dan kebenaran label, terutama jika foto sangat mirip muncul pada kelas atau split berbeda. Opsi yang mengizinkan near-duplicate lintas kelas dapat membuat skor evaluasi terlalu optimistis. Skrip tidak mengubah atau menghapus foto dataset secara otomatis.

Instal dependensi dari folder proyek:

```powershell
python -m pip install -r requirements.txt
```

Pelatihan hanya dilakukan pengembang secara terpisah ketika ingin memperbarui model. Aplikasi Streamlit tidak menjalankan proses training. Untuk membuat atau memperbarui model dari folder kelas yang ada di proyek:

```powershell
python train_model.py --source-dir "buah jeruk"
```

Jika folder kelas berisi gambar identik atau sangat mirip dengan label berbeda, periksa labelnya terlebih dahulu. Training tetap dapat dipaksa dengan `--allow-cross-class-near-duplicates`, tetapi gambar tersebut dapat masuk ke split berbeda sehingga skor evaluasi kurang tepercaya; penggunaan opsi ini dicatat di `models/training_summary.json`.

Atau, untuk dataset yang sudah memiliki folder `train/`, `validation/`, dan `test/`:

```powershell
python train_model.py --data-root "dataset"
```

Untuk menjalankan prediksi dari terminal:

```powershell
python predict.py --image "path\ke\foto_jeruk.jpg"
```

Classifier `citrus_mobilenet_svm.joblib`, ringkasan metrik, confusion matrix, dan CSV perbandingan prediksi test disimpan di folder model. Perintah terminal `predict.py` dan halaman pemeriksaan Streamlit memakai classifier serta jaringan MobileNet yang sama. Akurasi training hanya berlaku untuk data evaluasi dan tidak menjamin kinerja pada foto lapangan.

## Contoh foto

Tidak ada foto contoh diagnosis yang disertakan agar aplikasi tidak menampilkan hasil contoh seolah-olah telah divalidasi. Gunakan foto JPG/JPEG, PNG, atau WebP maksimal 8 MB; sisi gambar minimal 64 piksel. Foto satu buah utuh, tajam, terpusat, dengan cahaya merata dan latar sederhana.

## Privasi

- Akun dan riwayat disimpan pada basis data yang dikonfigurasi: SQLite untuk lokal atau PostgreSQL untuk hosting.
- Foto diproses di server aplikasi menggunakan model yang disertakan dan tidak dikirim ke API AI eksternal. Foto asli tidak disimpan ke riwayat.
- Ringkasan pengamatan hanya disimpan jika pengguna memilih **Simpan ke riwayat**.
- Untuk diagnosis, karantina, pemangkasan, atau penggunaan pestisida, ikuti saran tenaga kompeten dan aturan setempat.
