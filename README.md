# Sistem Deteksi Kemiripan Wajah Berbasis Deep Learning untuk Verifikasi Identitas

Proyek skripsi Teknik Informatika.

## Alur Sistem
1. Deteksi dan penyejajaran wajah dengan **MTCNN**
2. Ekstraksi embedding 512 dimensi dengan **FaceNet** (InceptionResnetV1, pretrained VGGFace2)
3. Kemiripan dihitung dengan **cosine similarity**
4. Keputusan: similarity >= threshold berarti orang yang sama

Threshold ditentukan dari data LFW train, lalu diuji pada LFW test dan dataset primer.

## Hasil

> Angka di bawah dihasilkan **sebelum** pemilihan wajah diubah menjadi `center_weighted_size`. Jalankan ulang notebook untuk memperbaruinya.

| Data | Pasangan | Threshold | Accuracy | F1 | AUC | EER | FAR | FRR |
|---|---|---|---|---|---|---|---|---|
| LFW train | 300 | 0,3925 | 97,67% | 0,976 | 0,981 | 2,33% | 0,00% | 4,67% |
| LFW test | 300 | 0,3925 | 95,67% | 0,956 | 0,966 | 7,34% | 1,36% | 7,19% |
| Primer (threshold LFW) | 120 | 0,3925 | 80,83% | 0,839 | 0,983 | 6,67% | 38,33% | 0,00% |
| Primer (threshold sendiri) | 120 | 0,4917 | 94,17% | 0,945 | 0,983 | 6,67% | 11,67% | 0,00% |

Catatan:
- Angka LFW berasal dari sampel 300 pasangan per split (`MAX_LFW_PAIRS = 300`), bukan seluruh pasangan.
- Dataset primer kecil: 2 orang, 16 foto.
- "Threshold sendiri" dipilih dan diuji pada data yang sama, sehingga hasilnya cenderung optimistis.

## Menjalankan
Dibuat dengan Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m ipykernel install --user --name skripsi-wajah --display-name "Python (skripsi-wajah)"
jupyter lab skripsi_deteksi_kemiripan_wajah.ipynb
```

## Aplikasi Demo (Streamlit)

```bash
streamlit run app.py
```

Aplikasi terbuka di browser pada `http://localhost:8501`. Fiturnya verifikasi 1:1 dan verifikasi identitas
terhadap `dataset_primer/`. Threshold dibaca dari `hasil/konfigurasi.json` yang dibuat notebook.

## Dataset
Dataset tidak disertakan di repository ini.

- **LFW**: letakkan di `dataset_lfw/`, berisi folder foto per orang serta `matchpairsDevTrain.csv`,
  `mismatchpairsDevTrain.csv`, `matchpairsDevTest.csv`, dan `mismatchpairsDevTest.csv`.
- **Primer**: `dataset_primer/<nama_orang>/foto.jpg`, minimal 2 foto per orang, dengan persetujuan pemilik foto.
