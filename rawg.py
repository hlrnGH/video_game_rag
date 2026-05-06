import requests
import time
import os
import pickle
from dotenv import load_dotenv

load_dotenv()

RAWG_API_KEY = os.getenv("RAWG_API_KEY")
RAWG_BASE_URL = "https://api.rawg.io/api"
RAWG_RATE_LIMIT_DELAY = 0.2  # secondes entre chaque requête
PICKLE_PATH = "./data/raw_games.pkl"


def fetch_rawg(endpoint: str, params: dict = {}) -> dict:
    """Effectue une requête GET sur l'API RAWG et retourne le JSON."""
    response = requests.get(
        f"{RAWG_BASE_URL}/{endpoint}",
        params={"key": RAWG_API_KEY, **params}
    )
    response.raise_for_status()
    return response.json()


def fetch_game_list(page: int, page_size: int) -> list[dict]:
    """Récupère une page de jeux triés par popularité (nombre d'ajouts utilisateurs)."""
    data = fetch_rawg("games", {
        "page": page,
        "page_size": page_size,
        "ordering": "-added",
    })
    return data.get("results", [])


def extract_genre_names(game: dict) -> str:
    """Extrait les noms de genres sous forme de chaîne CSV."""
    return ", ".join(g["name"] for g in game.get("genres", []))


def extract_platform_names(game: dict) -> str:
    """Extrait les noms de plateformes sous forme de chaîne CSV."""
    return ", ".join(p["platform"]["name"] for p in game.get("platforms", []))


def game_to_text(game: dict) -> str:
    """
    Convertit un jeu RAWG en texte embedable.
    Le synopsis est inclus uniquement s'il est disponible dans la réponse liste.
    """
    text = (
        f"Titre : {game.get('name', '')}\n"
        f"Genres : {extract_genre_names(game)}\n"
        f"Plateformes : {extract_platform_names(game)}\n"
        f"Date de sortie : {game.get('released', 'inconnue')}\n"
        f"Note : {game.get('rating', 0)}/5 "
        f"— Metacritic : {game.get('metacritic', 'N/A')}\n"
    )
    synopsis = game.get("description_raw", "").strip()
    if synopsis:
        text += f"Synopsis : {synopsis}"
    return text


def build_game_document(game_summary: dict) -> dict:
    """Construit un document indexable depuis le résumé de liste RAWG."""
    return {
        "id": f"game_{game_summary['id']}",
        "contenu": game_to_text(game_summary),
        "metadata": {
            "titre": game_summary.get("name", ""),
            "date_sortie": game_summary.get("released", "") or "",
            "note_rawg": game_summary.get("rating", 0) or 0,
            "note_metacritic": game_summary.get("metacritic", 0) or 0,
            "genres": extract_genre_names(game_summary),
            "plateformes": extract_platform_names(game_summary),
            "rawg_id": game_summary["id"],
        }
    }


def save_game_documents(game_documents: list[dict]) -> None:
    """Sauvegarde les documents bruts en pickle pour éviter de retaper l'API."""
    os.makedirs(os.path.dirname(PICKLE_PATH), exist_ok=True)
    with open(PICKLE_PATH, "wb") as f:
        pickle.dump(game_documents, f)
    print(f"{len(game_documents)} documents sauvegardés dans {PICKLE_PATH}.")


def load_game_documents() -> list[dict] | None:
    """Charge les documents depuis le pickle si disponible, sinon retourne None."""
    if not os.path.exists(PICKLE_PATH):
        return None
    with open(PICKLE_PATH, "rb") as f:
        game_documents = pickle.load(f)
    print(f"{len(game_documents)} documents chargés depuis le pickle.")
    return game_documents


def fetch_all_game_documents(page_size: int = 40) -> list[dict]:
    """
    Retourne les documents depuis le pickle si disponible,
    sinon récupère tous les jeux depuis RAWG en une seule requête par page.
    Sauvegarde le pickle après chaque page pour éviter de tout perdre en cas d'interruption.
    """
    cached_documents = load_game_documents()
    if cached_documents is not None:
        return cached_documents

    game_documents = []
    page = 1

    print("Récupération de tous les jeux depuis RAWG...")

    try:
        while True:
            game_summaries = fetch_game_list(page=page, page_size=page_size)
            if not game_summaries:
                break

            for game_summary in game_summaries:
                game_documents.append(build_game_document(game_summary))

            save_game_documents(game_documents)
            print(f"  Page {page} — {len(game_documents)} jeux récupérés au total.")
            time.sleep(RAWG_RATE_LIMIT_DELAY)
            page += 1

    except KeyboardInterrupt:
        print(f"\nInterruption — {len(game_documents)} jeux sauvegardés dans le pickle.")

    return game_documents