# Urutan Implementasi Asisten Kebijakan HR

Bangun asisten dari pembacaan PDF hingga antarmuka Gradio. Selesaikan pencarian
kutipan sebelum menghubungkan model bahasa agar setiap tahap bisa diuji sendiri.
Contoh memakai folder `asisten-hr` dan impor Python `asisten_hr` yang digunakan
kode proyek.

| Tahap | File yang dikerjakan | Hasil yang diperiksa |
|---|---|---|
| 1. Siapkan proyek | [`pyproject.toml`](../pyproject.toml), [`.gitignore`](../.gitignore), [`.env.example`](../.env.example) | Ikuti langkah 1 di [panduan instalasi HR](../README.md#menjalankan-asisten-kebijakan-hr). Letakkan PDF di `asisten-hr/data/raw/` dan CSV attrition di folder induk `asisten-hr`. Kunci API baru diperlukan saat mulai menguji layanan cloud. |
| 2. Siapkan kutipan PDF | [`ingestion.py`](../src/asisten_hr/ingestion.py), [`embeddings.py`](../src/asisten_hr/embeddings.py) | Buat `read_handbooks()` di `ingestion.py` untuk membaca dan memecah teks PDF. Setiap kutipan memiliki ID unik, nama dokumen, dan halaman. Gunakan MiniLM di `embeddings.py` untuk mengubah teks menjadi vektor. |
| 3. Indeks dan cari kutipan | [`vector_store.py`](../src/asisten_hr/vector_store.py), [`retrieval.py`](../src/asisten_hr/retrieval.py) | Simpan kutipan dan vektor di Qdrant lokal. Jalankan [latihan pencarian THR](#latihan-pencarian-thr-lokal) sebelum menghubungkan model bahasa. |
| 4. Susun dan validasi jawaban | [`schemas.py`](../src/asisten_hr/schemas.py), [`generation.py`](../src/asisten_hr/generation.py) | Jalankan [uji OpenRouter](#uji-openrouter-tahap-4) dengan satu kutipan contoh. Periksa jawaban dan ID sitasinya. |
| 5. Sambungkan alur RAG | [`pipeline.py`](../src/asisten_hr/pipeline.py) | Fungsi `ask()` menjalankan pencarian, generasi, dan validasi. Jalankan [tes alur RAG](#tes-lokal-tahap-5-dan-6) untuk bukti yang tersedia, bukti kosong, dan sitasi yang keliru. |
| 6. Bangun tampilan | [`frontend/app.py`](../frontend/app.py) | Jalankan [tes tampilan Gradio](#tes-lokal-tahap-5-dan-6) dengan jawaban contoh. Pastikan nama regulasi dan nomor halaman muncul di bagian sumber. |
| 7. Rangkai aplikasi HR | [`frontend/hr_policy.py`](../frontend/hr_policy.py) | Isi `QDRANT_HOST`, `QDRANT_API_KEY`, dan `RUN_LIVE=true` sesuai [panduan konfigurasi HR](../README.md#menjalankan-asisten-kebijakan-hr). Jalankan `python -m frontend.hr_policy` dari `asisten-hr`. Uji pertanyaan regulasi dan statistik. Pertanyaan “Umur berapa yang paling banyak resign?” dihitung langsung dari CSV lokal tanpa memanggil Qdrant atau OpenRouter. |
| 8. Periksa proyek lengkap | [`test_hr_policy.py`](../tests/test_hr_policy.py), [`README.md`](../README.md), [`START_HERE.md`](../../START_HERE.md) | Jalankan [seluruh tes](#pemeriksaan-akhir-tahap-8) dan ulangi alur peserta dari menyalin template `.env` hingga mencoba pertanyaan di Gradio. |

## Latihan Pencarian THR Lokal

Selesaikan tahap 1–3, lalu simpan contoh ini sebagai `try_retrieval.py` di
folder `asisten-hr`. Jalankan `python try_retrieval.py` dari folder itu dengan
lingkungan Python yang sudah diaktifkan. Qdrant berjalan di memori sehingga
latihan tidak memerlukan akun cloud atau `.env`. MiniLM mungkin perlu
diunduh saat pertama digunakan.

```python
from pathlib import Path

from asisten_hr.embeddings import get_embeddings, get_tokenizer
from asisten_hr.ingestion import read_handbooks
from asisten_hr.retrieval import retrieve
from asisten_hr.vector_store import create_vector_store, index_documents

pdf = Path("data/raw/Permenaker No. 6 Tahun 2016 - THR.pdf")
tokenizer = get_tokenizer()
passages = read_handbooks([pdf], tokenizer)
store = create_vector_store(get_embeddings())
try:
    count = index_documents(store, passages, tokenizer)
    print(f"{count} kutipan terindeks")
    for passage in retrieve("Kapan THR dibayar?", store, tokenizer):
        print("\n" + passage.metadata["source_url"])
        print(passage.page_content)
finally:
    store.client.close()
```

Periksa apakah hasil memuat **Permenaker No. 6 Tahun 2016, halaman 5 PDF**
dan kutipan yang menyebut tenggat pembayaran THR. Urutan hasil bisa berbeda.
Jika kutipan yang relevan sudah terlihat, lanjutkan ke generasi jawaban dan Gradio.

## Uji OpenRouter Tahap 4

Dari folder `asisten-hr`, salin [`.env.example`](../.env.example) ke `.env`
jika file itu belum ada. Isi `LLM_MODEL` dan `OPENROUTER_API_KEY` sesuai
[panduan konfigurasi HR](../README.md#menjalankan-asisten-kebijakan-hr). Uji ini memakai
satu kutipan fiktif sehingga bisa dijalankan sebelum menyiapkan Qdrant Cloud.

Simpan contoh sebagai `try_generation.py`, lalu jalankan
`python try_generation.py` dari folder `asisten-hr`.

```python
import os

from dotenv import load_dotenv
from langchain_core.documents import Document

from asisten_hr.generation import build_chain, make_generator
from asisten_hr.schemas import validate_answer

load_dotenv(".env")
model = os.getenv("LLM_MODEL", "").strip()
api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
if not model or not api_key:
    raise SystemExit("Isi LLM_MODEL dan OPENROUTER_API_KEY di .env.")

evidence = [Document(
    page_content="Pelatihan karyawan berlangsung di Ruang Melati.",
    metadata={"chunk_id": "uji/1"},
)]
chain = build_chain(model, api_key, max_tokens=2048)
generate = make_generator(chain, max_calls=1)
answer = validate_answer(generate("Di mana pelatihan karyawan berlangsung?", evidence), evidence)
print(answer["status"])
print(answer["answer"])
print(answer["citation_ids"])
```

Hasil yang diharapkan adalah status `answered`, jawaban yang menyebut
**Ruang Melati**, dan ID sitasi `['uji/1']`. Jika OpenRouter membatasi
permintaan dengan HTTP 429, coba lagi nanti. Sementara itu, lanjutkan tes
lokal tahap 5 dan 6.

## Tes Lokal Tahap 5 dan 6

Dengan lingkungan Python proyek aktif, jalankan dari folder `asisten-hr`.
Tambahan `dev` memasang pytest dan dependensi tes.

```bash
python -m pip install -e ".[hr,dev]"
```

**Tahap 5.** Periksa bahwa alur menerima jawaban bersitasi, menolak ID yang
tidak sah, dan mengembalikan `insufficient_evidence` tanpa memanggil model
saat hasil pencarian kosong.

```bash
python -m pytest -q tests/test_core.py -k "generation_budget_and_ui_escaping or bad_citations or empty_evidence"
```

**Tahap 6.** Periksa bahwa Gradio menampilkan contoh pertanyaan dan menaruh nama
regulasi serta halaman yang dikutip sebelum bagian detail.

```bash
python -m pytest -q tests/test_hr_policy.py -k "chat_shows_examples_and_cited_sources"
```

Kedua perintah memakai data uji dan bisa dijalankan tanpa memanggil layanan cloud.

## Pemeriksaan Akhir Tahap 8

Jika belum memasang tambahan `dev`, jalankan perintah instalasi di tahap 5–6
terlebih dahulu. Dari folder `asisten-hr`, jalankan seluruh tes.

```bash
python -m pytest -q
```

`passed` berarti tes berhasil. Beberapa uji integrasi opsional dapat tampil
sebagai `skipped`. Setelah itu, jalankan `python -m frontend.hr_policy` dengan
konfigurasi tahap 7. Di Gradio, coba satu pertanyaan regulasi untuk memeriksa
sitasi dan satu pertanyaan attrition untuk memeriksa hitungan CSV lokal.
