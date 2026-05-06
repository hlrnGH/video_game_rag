import streamlit as st
from vector_db import get_embedding_model, get_chroma_collection
from rag import answer_question, retrieve_relevant_chunks

st.set_page_config(
    page_title="RAG Jeux Vidéo",
    page_icon="🎮",
    layout="centered",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": None
    }
)

st.markdown("""
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        .block-container {padding-top: 2rem;}
    </style>
""", unsafe_allow_html=True)

st.title("🎮 Assistant Jeux Vidéo")
st.caption("Trouve ton prochain jeu préféré")

st.divider()


@st.cache_resource
def load_resources():
    """Charge le modèle et la collection une seule fois."""
    embedding_model = get_embedding_model()
    collection = get_chroma_collection(embedding_model)
    return embedding_model, collection


embedding_model, collection = load_resources()

if collection.count() == 0:
    st.error("Base vectorielle vide. Lancez d'abord : python main.py --mode index")
    st.stop()

st.caption(f"🗄️ {collection.count()} jeux indexés")

st.divider()

question = st.text_input(
    label="",
    placeholder="Ex: Un RPG post-apocalyptique en monde ouvert ?",
    label_visibility="collapsed"
)

if question:
    with st.spinner("Recherche en cours..."):
        response = answer_question(question, embedding_model, collection)

    st.markdown("---")
    st.markdown(response)