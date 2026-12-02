# tf-idf-v-lstm-spam-detection

# UTS NLP — Kelompok 5: Deteksi Spam Komentar YouTube

Klasifikasi teks biner (**spam vs ham**) pada komentar YouTube menggunakan **YouTube Spam Collection** dari UCI Machine Learning Repository. Proyek membandingkan baseline **TF-IDF + Logistic Regression** dengan model **BiLSTM** (TensorFlow/Keras).

## 📝 Lisensi

Kode dalam repo ini dilisensikan under **MIT License**. Dataset mengikuti lisensi aslinya (**CC BY 4.0**).

---

## 📊 Dataset

| Item | Keterangan |
|---|---|
| **Nama** | YouTube Spam Collection |
| **Sumber primer** | [UCI ML Repository](https://archive.ics.uci.edu/dataset/380/youtube%2Bspam%2Bcollection) |
| **DOI** | 10.24432/C58885 |
| **Pembuat** | T.C. Alberto & J.V. Lochter (2015) |
| **Lisensi** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **Bahasa** | Inggris |
| **Jumlah** | 1.956 komentar, 2 kelas (0 = ham, 1 = spam) |
| **Asal** | 5 file CSV per video (Psy, KatyPerry, LMFAO, Eminem, Shakira) |

**Paper rujukan:**
> Alberto, T.C., Lochter, J.V., Almeida, T.A. "TubeSpam: Comment Spam Filtering on YouTube". *IEEE ICMLA'15*, Miami, FL, USA, Desember 2015.

**Catatan legalitas:**
- Dataset diunduh otomatis via script dari URL resmi UCI — **file mentah tidak di-redistribusi** di repo (sesuai CC BY 4.0).
- Kolom `AUTHOR` tidak dipakai sebagai fitur.
- Contoh teks di laporan dianonimkan.

---

## 🗂️ Struktur Repo

```
.
├── NLP_MIDTERM.ipynb     # Notebook utama
├── README.md             # Dokumen ini
├── requirements.txt      # Dependensi Python
└── .gitignore            # File yang tidak di-commit
```

---

## 🚀 Cara Menjalankan

### Opsi 1 — Google Colab (disarankan)
1. Buka [Google Colab](https://colab.research.google.com/)
2. **Runtime > Change runtime type > T4 GPU**
3. **File > Upload notebook** → pilih `NLP_MIDTERM.ipynb`
4. **Runtime > Run all**

Dataset otomatis diunduh dari UCI saat notebook dijalankan (Cell 2).

### Opsi 2 — Lokal
```bash
git clone https://github.com/<username>/<repo>.git
cd <repo>
pip install -r requirements.txt
jupyter notebook NLP_MIDTERM.ipynb
```

---

## ⚙️ Environment & Reproducibility

| Item | Nilai |
|---|---|
| **Python** | 3.10+ |
| **TensorFlow** | 2.15+ |
| **GPU** | NVIDIA T4 (Colab) |
| **Random seed** | `42` (global: `random`, `numpy`, `tensorflow`) |
| **Split** | Stratified 70/15/15 |
| **TF-IDF** | `max_features=5000`, `ngram_range=(1,2)`, fit **hanya di train** |
| **LSTM** | Embedding 128 → BiLSTM 64 → Dropout 0.5 → Dense 32 → Dense 1 (sigmoid) |
| **Training** | Adam, `binary_crossentropy`, batch 32, max 30 epoch, EarlyStopping (patience 5) |

---

## 📈 Hasil

| Model | Macro-F1 (Test) | Accuracy (Test) |
|---|---|---|
| TF-IDF + Logistic Regression | _isi dari Cell 9_ | _isi dari Cell 9_ |
| BiLSTM | _isi dari Cell 15_ | _isi dari Cell 15_ |

> Isi setelah notebook dijalankan. Detail per-class F1 & confusion matrix ada di Cell 9 dan 15.

---

## 🔍 Ringkasan Pipeline

1. **Download** dataset dari UCI via script (Cell 2)
2. **EDA** — missing values, distribusi kelas, duplikat, panjang teks, contoh per kelas (Cell 3–5)
3. **Cleaning** — drop missing/duplikat, lowercase, hapus URL/mention (Cell 6)
4. **Split** — stratified 70/15/15, seed 42 (Cell 7)
5. **Baseline** — TF-IDF + Logistic Regression (Cell 8)
6. **LSTM** — Tokenizer (fit di train) → Embedding → BiLSTM → evaluasi (Cell 9–14)
7. **Error analysis** — 8 contoh salah prediksi (Cell 15)
8. **Attention manual** — 3 token, softmax, context vector (Cell 16)
9. **Demo** — prediksi teks baru (Cell 17)
10. **Rencana UAS** — fine-tune BERT/DistilBERT (Cell 18)

---

## 📚 Referensi

1. Alberto, T.C., Lochter, J.V., Almeida, T.A. (2015). *TubeSpam: Comment Spam Filtering on YouTube*. IEEE ICMLA'15.
2. UCI Machine Learning Repository. *YouTube Spam Collection*. https://doi.org/10.24432/C58885
3. TensorFlow/Keras Documentation. https://www.tensorflow.org/
4. scikit-learn Documentation. https://scikit-learn.org/
