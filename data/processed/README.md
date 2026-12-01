# Data Hasil Pemrosesan Asisten Kebijakan HR

Saat startup, aplikasi membaca [PDF referensi](../raw/README.md) dan
memecahnya menjadi kutipan di memori. Koleksi Qdrant Cloud menyimpan kutipan,
metadata halaman, dan vektor. Aplikasi menyiapkan koleksi dari PDF yang
dikonfigurasi setiap kali korpus berubah.

Unduh [CSV IBM HR Analytics](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
dan simpan `WA_Fn-UseC_-HR-Employee-Attrition.csv` di folder induk
`asisten-hr`. Aplikasi menghitung statistik langsung dari file itu saat diminta.

Folder ini tersedia untuk hasil ekstraksi yang ingin disimpan secara manual
saat latihan. Lihat [arsitektur aplikasi](../../docs/architecture.md) untuk
alur penyimpanan yang digunakan saat startup.
