"""Aplikasi demo verifikasi wajah. Jalankan: streamlit run app.py"""
import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).parent
PRIMER_DIR = BASE_DIR / "dataset_primer"
CONFIG_FILE = BASE_DIR / "hasil" / "konfigurasi.json"
DEFAULT_THRESHOLD = 0.3925
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_SIDE = 1024


@st.cache_resource(show_spinner="Memuat model...")
def load_models():
    mtcnn = MTCNN(image_size=160, margin=20, min_face_size=40,
                  thresholds=[0.6, 0.7, 0.7], post_process=True,
                  keep_all=False, selection_method="center_weighted_size")
    resnet = InceptionResnetV1(pretrained="vggface2").eval()
    return mtcnn, resnet


@torch.no_grad()
def analyze(src):
    """Kembalikan (embedding, potongan wajah), atau (None, None) bila wajah tidak terdeteksi."""
    mtcnn, resnet = load_models()
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    face = mtcnn(img)
    if face is None:
        return None, None
    emb = torch.nn.functional.normalize(resnet(face.unsqueeze(0)), p=2, dim=1)[0].numpy()
    crop = (face * 128 + 127.5).clamp(0, 255).byte().permute(1, 2, 0).numpy()
    return emb, crop


@st.cache_data(show_spinner="Memproses galeri...")
def gallery_embedding(files):
    """files: tuple (path, waktu_ubah) agar cache diperbarui bila foto berubah."""
    embs = [e for e, _ in (analyze(p) for p, _ in files) if e is not None]
    if not embs:
        return None, 0
    mean = np.mean(embs, axis=0)
    return mean / np.linalg.norm(mean), len(embs)


def default_threshold():
    try:
        return float(json.loads(CONFIG_FILE.read_text())["threshold"])
    except (OSError, ValueError, KeyError):
        return DEFAULT_THRESHOLD


def upload(label, key):
    return st.file_uploader(label, type=[e[1:] for e in IMG_EXT], key=key)


def show_face(crop, caption):
    if crop is None:
        st.error(f"{caption}: wajah tidak terdeteksi. Gunakan foto lain.")
    else:
        st.image(crop, caption=f"{caption}: wajah yang dipakai", width=200)


def show_result(score, threshold, match_text, mismatch_text):
    st.metric("Cosine similarity", f"{score:.3f}", f"{score - threshold:+.3f} dari threshold")
    if score >= threshold:
        st.success(match_text)
    else:
        st.error(mismatch_text)


st.set_page_config(page_title="Verifikasi Wajah", page_icon="🧑")
st.title("Sistem Deteksi Kemiripan Wajah")
st.caption("MTCNN + FaceNet (InceptionResnetV1, VGGFace2)")

threshold = st.sidebar.slider("Threshold", 0.0, 1.0, round(default_threshold(), 4), 0.0001,
                              format="%.4f")
st.sidebar.caption("Nilai awal diambil dari hasil/konfigurasi.json bila ada.")

tab_pair, tab_identity = st.tabs(["Verifikasi 1:1", "Verifikasi identitas"])

with tab_pair:
    cols = st.columns(2)
    results = []
    for i, col in enumerate(cols):
        with col:
            f = upload(f"Foto {'A' if i == 0 else 'B'}", f"pair{i}")
            if f:
                emb, crop = analyze(f)
                show_face(crop, f"Foto {'A' if i == 0 else 'B'}")
                results.append(emb)
    if len(results) == 2 and all(e is not None for e in results):
        show_result(float(np.dot(*results)), threshold, "ORANG YANG SAMA", "ORANG BERBEDA")

with tab_identity:
    people = sorted(p.name for p in PRIMER_DIR.iterdir() if p.is_dir()) if PRIMER_DIR.is_dir() else []
    if not people:
        st.info("Belum ada data. Isi folder dataset_primer/<nama_orang>/ lalu muat ulang halaman.")
    else:
        person = st.selectbox("Identitas yang diklaim", people)
        probe = upload("Foto yang diperiksa", "probe")
        if probe:
            emb, crop = analyze(probe)
            show_face(crop, "Foto")
            if emb is not None:
                files = tuple((str(p), p.stat().st_mtime)
                              for p in sorted((PRIMER_DIR / person).iterdir())
                              if p.suffix.lower() in IMG_EXT)
                gallery, used = gallery_embedding(files)
                if gallery is None:
                    st.error("Tidak ada wajah yang terdeteksi pada foto galeri orang ini.")
                else:
                    st.caption(f"Dibandingkan dengan rata-rata {used} foto galeri.")
                    show_result(float(np.dot(emb, gallery)), threshold,
                                "IDENTITAS TERVERIFIKASI", "IDENTITAS DITOLAK")
