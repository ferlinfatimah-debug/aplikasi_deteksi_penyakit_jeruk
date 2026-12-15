# CitraCare Android

Aplikasi Flutter ini membuka aplikasi CitraCare yang sudah dihosting melalui
WebView Android. Hosting publik dengan HTTPS diperlukan; APK tidak memuat
server Streamlit atau model deteksi secara lokal.

## Menjalankan dan membangun APK

1. Pasang Flutter, Android Studio, Android SDK command-line tools, dan JDK 17.
2. Dari folder `mobile_app`, jalankan `flutter pub get`.
3. Uji aplikasi dengan `flutter run` pada perangkat atau emulator Android.
4. Saat aplikasi dibuka pertama kali, masukkan URL publik yang diawali `https://`.
   URL akan disimpan dan digunakan lagi saat aplikasi dibuka berikutnya.
5. Untuk APK uji: `flutter build apk --debug`.
6. Untuk APK rilis: `flutter build apk --release`. Siapkan konfigurasi signing
   sendiri sebelum mendistribusikan build produksi.

Pemilih foto Android digunakan untuk memilih gambar daun. Izin kamera hanya
diminta jika halaman HTTPS meminta akses kamera.
