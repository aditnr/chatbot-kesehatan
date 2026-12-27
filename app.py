import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer
from percakapan import balas

st.title("Chatbot Informasi Kesehatan")
st.caption("Hanya untuk informasi umum, bukan pengganti konsultasi dokter.")

@st.cache_resource
def muat():
    df = pd.read_csv("dataset_chatbot_kesehatan.csv")
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    emb = model.encode(df["pertanyaan"].tolist(), normalize_embeddings=True)
    return df, model, emb

df, model, emb = muat()

# Mengambil 3 intent termirip: (skor, pertanyaan, jawaban)
def cari(teks):
    q = model.encode([teks], normalize_embeddings=True)
    skor = emb @ q[0]
    hasil = df.assign(skor=skor).sort_values("skor", ascending=False)
    hasil = hasil.drop_duplicates("intent").head(3)
    return list(zip(hasil["skor"], hasil["pertanyaan"], hasil["jawaban"]))

if "riwayat" not in st.session_state:
    st.session_state.riwayat = []
    st.session_state.state = {}

tanya = st.chat_input("Tulis pertanyaan Anda")
if tanya:
    jawab = balas(tanya, cari, st.session_state.state)
    st.session_state.riwayat += [("user", tanya), ("assistant", jawab)]

for peran, isi in st.session_state.riwayat:
    st.chat_message(peran).markdown(isi)
