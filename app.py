import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer

st.title("Chatbot Informasi Kesehatan")
st.caption("Hanya untuk informasi umum, bukan pengganti konsultasi dokter.")

@st.cache_resource
def muat():
    df = pd.read_csv("dataset_chatbot_kesehatan.csv")
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    emb = model.encode(df["pertanyaan"].tolist(), normalize_embeddings=True)
    return df, model, emb

df, model, emb = muat()

def chatbot(pertanyaan, yakin=0.75, minimal=0.5):
    q = model.encode([pertanyaan], normalize_embeddings=True)
    skor = emb @ q[0]
    urut = skor.argsort()[::-1]
    i = urut[0]
    if skor[i] < minimal:
        return "Maaf, saya belum memahami pertanyaan Anda."
    if skor[i] < yakin:
        saran = df.iloc[urut].drop_duplicates("intent").head(3)["pertanyaan"]
        return "Mungkin maksud Anda:\n- " + "\n- ".join(saran)
    return df["jawaban"].iloc[i]

tanya = st.chat_input("Tulis pertanyaan Anda")
if tanya:
    st.chat_message("user").write(tanya)
    st.chat_message("assistant").markdown(chatbot(tanya))
