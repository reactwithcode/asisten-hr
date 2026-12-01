# Asisten Kebijakan HR

Proyek ide nomor 6 dari AI Engineer Batch 1. Aplikasi menjawab pertanyaan
regulasi ketenagakerjaan Indonesia berdasarkan kutipan PDF dan menghitung
statistik attrition dari CSV lokal.

## Menjalankan Asisten Kebijakan HR

[Urutan implementasi dari awal](docs/hr_implementation_guide.md) mencantumkan
file yang dikerjakan dan hasil yang perlu diperiksa di setiap tahap.
Untuk sesi kelas, [code-along siswa](docs/hr_student_code_along.md) dimulai
dari folder kosong dan menyertakan kode lengkap di setiap tahap.

Chatbot HR menjawab pertanyaan tentang regulasi ketenagakerjaan dan menghitung
statistik attrition dari CSV. Ikuti langkah berikut dari terminal.

1. Buka folder `asisten-hr` dengan Python 3.11 atau 3.12. Buat lingkungan dengan
   `python -m venv .venv`. Aktifkan lewat `.\.venv\Scripts\Activate.ps1` di
   PowerShell atau `source .venv/bin/activate` di macOS/Linux. Jalankan
   `python -m pip install -e ".[hr]"`.
2. Jika belum punya `.env`, salin `.env.example` menjadi `.env`. Lima path PDF
   demo sudah tersedia di template.
3. Isi `QDRANT_HOST` dengan URL HTTPS cluster Qdrant Cloud dan `QDRANT_API_KEY`
   dengan key yang boleh membuat dan menulis koleksi. Isi `OPENROUTER_API_KEY`,
   setel `LLM_MODEL=baidu/ernie-5.5-flash-preview:free` dan `RUN_LIVE=true`.
4. Jalankan `python -m frontend.hr_policy`. Pada startup pertama, aplikasi
   menyiapkan model pencarian dan mengindeks PDF. Tunggu sampai URL lokal
   muncul di terminal, lalu buka URL itu, pilih contoh, dan kirim pertanyaannya.
   Saat dijalankan ulang, aplikasi memakai koleksi yang sudah lengkap untuk PDF yang sama.

Jika startup meminta pengaturan `.env`, isi nama variabel yang disebut di terminal,
lalu jalankan ulang aplikasi.

Jika model gratis sedang sibuk, coba lagi setelah beberapa saat atau pilih
contoh statistik yang dihitung lokal. Jika jatah delapan percobaan generasi
habis, hentikan proses dengan Ctrl+C dan jalankan kembali perintah di langkah 4.

Unduh [CSV IBM HR Analytics](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
untuk mencoba statistik. Letakkan `WA_Fn-UseC_-HR-Employee-Attrition.csv` di
folder induk `asisten-hr`. Pertanyaan seperti “umur berapa yang paling banyak
resign” menghitung jumlah `Attrition=Yes` per usia dari file tersebut.
Untuk pertanyaan tentang usia atau gaji sebagai alasan keluar, chatbot
membandingkan proporsi `Attrition=Yes` di bawah dan di atas atau sama dengan
median masing-masing variabel. Perbandingan tersebut tidak menetapkan penyebab.
Perhitungan dilakukan lokal, dan CSV tidak dikirim ke Qdrant atau OpenRouter.

Jawaban regulasi menyebut dokumen dan halaman dari [lima PDF referensi](data/raw/README.md).

Untuk mengganti sumber, setel `HR_HANDBOOK_PDF` dan pisahkan path di
`HR_ADDITIONAL_PDFS` dengan `|`. Path relatif dihitung dari folder `asisten-hr`.
Gunakan PDF berteks yang disetujui untuk diproses di Qdrant Cloud dan OpenRouter.
Simpan handbook internal di luar repositori. Jika mengganti model OpenRouter,
pilih model yang mendukung JSON Schema.

Embedding dibuat di CPU lokal. Qdrant Cloud menyimpan vektor dan kutipan
handbook pada koleksi khusus proyek.
OpenRouter menerima pertanyaan dan kutipan hasil pencarian. Ajukan pertanyaan
kebijakan umum tanpa data pribadi. Gradio berjalan di loopback tanpa tautan publik.

### Mengenali koleksi Qdrant aktif

Setelah startup, cari baris **Koleksi Qdrant aktif adalah** di terminal.
Salin nama lengkap `hr_policy_…` ke kotak **Search Collection** pada dashboard
Qdrant Cloud untuk menemukan koleksi yang dipakai chatbot.

Perubahan dokumen atau model embedding dapat menghasilkan koleksi baru. Saat
merapikan koleksi, cocokkan nama lengkapnya dengan terminal dan pastikan
koleksi lama juga tidak dipakai aplikasi lain. Jika koleksi lama dihapus,
chatbot akan membangun ulang indeksnya ketika konfigurasi dokumen lama
digunakan kembali. PDF di proyek tetap tersedia.

## Struktur proyek

- [Arsitektur aplikasi](docs/architecture.md) mengikuti alur PDF, pencarian, dan jawaban.
- [Dokumen referensi](data/raw/README.md) merinci lima PDF regulasi.
- [Data hasil pemrosesan](data/processed/README.md) menjelaskan penyimpanan kutipan dan statistik.
- [Catatan QA](reports/qa/STATUS.md) memisahkan pengujian aplikasi HR dari catatan workshop lama.

`asisten-hr` adalah nama folder dan distribusi Python, sementara `asisten_hr`
adalah nama modul impor yang dipakai kode dan notebook. Jalankan aplikasi HR
dengan `python -m frontend.hr_policy`.

## Referensi workshop RAG finansial

[Panduan workshop RAG finansial](docs/learning_guide.md) mendampingi notebook dan
contoh finansial BI/OJK. Entry point workshop adalah `python -m frontend.app`.
