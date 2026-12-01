# Arsitektur Asisten Kebijakan HR

Aplikasi punya dua jalur. Pertanyaan regulasi memakai RAG, yaitu mencari
kutipan dan memasukkannya ke prompt sebelum model menjawab. Pertanyaan
statistik yang didukung dihitung dari CSV di komputer pengguna.

## Saat aplikasi dimulai

1. [`frontend/hr_policy.py`](../frontend/hr_policy.py) membaca konfigurasi `.env`
   dan memilih PDF yang akan diindeks.
2. [`ingestion.py`](../src/asisten_hr/ingestion.py) membaca PDF dan memecah teks
   menjadi kutipan dengan ID, nama dokumen, dan nomor halaman.
3. [`embeddings.py`](../src/asisten_hr/embeddings.py) memakai MiniLM di CPU lokal
   untuk mengubah teks menjadi vektor berdimensi 384.
4. [`vector_store.py`](../src/asisten_hr/vector_store.py) memilih koleksi Qdrant
   Cloud berdasarkan nama model embedding dan isi kutipan. Koleksi menyimpan
   vektor, teks, dan metadata. Aplikasi memakai ulang koleksi yang jumlah
   kutipannya lengkap, lalu menampilkan namanya di terminal sebelum membuka
   Gradio di localhost.

## Saat peserta mengirim pertanyaan

```text
Gradio → answer_policy()
  Regulasi → ask() → cari kutipan di Qdrant Cloud
                  → kirim pertanyaan dan kutipan ke OpenRouter
                  → validasi bentuk jawaban dan ID sitasi
  Statistik attrition → baca CSV lokal → hitung agregat
  Hasil → render_result() → tampilkan jawaban di Gradio
```

[`pipeline.ask()`](../src/asisten_hr/pipeline.py) menjalankan jalur regulasi.
Pencarian mengembalikan hingga delapan kutipan. Model menyusun jawaban
berdasarkan kutipan tersebut, lalu [`schemas.py`](../src/asisten_hr/schemas.py)
memastikan ID sitasi berasal dari hasil pencarian. Kecocokan ID dapat
diperiksa otomatis. Kesesuaian isi jawaban dengan kutipan perlu diperiksa
dengan membaca sumber. Jika pencarian tidak menemukan kutipan, aplikasi
langsung menyatakan bukti tidak cukup.

Jalur statistik memakai kata kunci untuk memilih perhitungan yang tersedia.
Jumlah per usia dan perbandingan menurut median usia atau pendapatan dihitung
dari CSV saat pertanyaan diajukan. Jalur ini tidak memanggil Qdrant atau OpenRouter.

## Belajar dari kode

Mulai dari [latihan pencarian THR lokal](hr_implementation_guide.md#latihan-pencarian-thr-lokal).
Latihan memakai koleksi Qdrant di memori sebelum peserta menyambungkan aplikasi
ke Qdrant Cloud. Notebook finansial BI/OJK, pencarian hybrid, Ragas, dan
LangSmith dibahas di [panduan workshop RAG finansial](learning_guide.md).
