import os
import shutil
import argparse
from vector_db import get_embedding_model, get_chroma_collection, index_documents
from rawg import fetch_all_game_documents
from chunking import chunk_documents
from rag import answer_question

PICKLE_PATH = "./data/raw_games.pkl"
CHROMA_DB_PATH = "./chroma_db"


def run_indexation() -> None:
    """
    Phase 1 : récupère tous les jeux (cache pickle si dispo),
    applique le chunking, et indexe dans ChromaDB.
    À lancer une seule fois, ou pour mettre à jour la base.
    """
    print("=== INDEXATION ===")
    embedding_model = get_embedding_model()
    collection = get_chroma_collection(embedding_model)

    if collection.count() > 0:
        print(f"Collection déjà indexée ({collection.count()} chunks). Rien à faire.")
        return

    raw_documents = fetch_all_game_documents()
    chunked_documents = chunk_documents(raw_documents)
    index_documents(chunked_documents, embedding_model, collection)
    print("Indexation terminée.")


def run_chat() -> None:
    """
    Phase 2 : boucle interactive de questions-réponses.
    Nécessite que la base ChromaDB soit déjà indexée.
    """
    print("=== MODE CHAT ===")
    print("Chargement du modèle et de la base vectorielle...")
    embedding_model = get_embedding_model()
    collection = get_chroma_collection(embedding_model)

    if collection.count() == 0:
        print("La base vectorielle est vide. Lancez d'abord : python main.py --mode index")
        return

    print(f"Base chargée ({collection.count()} chunks). Tapez 'quit' pour quitter.\n")

    while True:
        question = input("Votre question : ").strip()
        if question.lower() in ["quit", "exit", "q"]:
            print("Au revoir.")
            break
        if not question:
            continue

        response = answer_question(question, embedding_model, collection)
        print(f"\nRéponse : {response}\n")


def run_refresh() -> None:
    """
    Supprime le pickle et la base ChromaDB puis relance l'indexation complète.
    À utiliser pour mettre à jour la base avec de nouvelles données RAWG.
    """
    print("=== REFRESH ===")
    if os.path.exists(PICKLE_PATH):
        os.remove(PICKLE_PATH)
        print("Pickle supprimé.")
    if os.path.exists(CHROMA_DB_PATH):
        shutil.rmtree(CHROMA_DB_PATH)
        print("ChromaDB supprimée.")
    run_indexation()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Jeux Vidéo — RAWG + Groq")
    parser.add_argument(
        "--mode",
        choices=["index", "chat", "refresh"],
        required=True,
        help="'index' pour indexer, 'chat' pour poser des questions, 'refresh' pour tout réindexer"
    )
    args = parser.parse_args()

    if args.mode == "index":
        run_indexation()
    elif args.mode == "chat":
        run_chat()
    elif args.mode == "refresh":
        run_refresh()