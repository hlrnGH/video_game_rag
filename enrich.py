import pickle
import requests
import time
import os
from dotenv import load_dotenv

load_dotenv()

RAWG_API_KEY = os.getenv("RAWG_API_KEY")
RAWG_BASE_URL = "https://api.rawg.io/api"
PICKLE_PATH = "./data/raw_games.pkl"
RATE_LIMIT_DELAY = 0.2


def fetch_description(game_id: int) -> str:
    """Récupère uniquement le synopsis d'un jeu depuis l'endpoint détail."""
    try:
        r = requests.get(
            f"{RAWG_BASE_URL}/games/{game_id}",
            params={"key": RAWG_API_KEY}
        )
        r.raise_for_status()
        return r.json().get("description_raw", "").strip()
    except requests.exceptions.HTTPError:
        return ""


def enrich_pickle():
    with open(PICKLE_PATH, "rb") as f:
        documents = pickle.load(f)

    total = len(documents)
    enriched = 0

    print(f"{total} jeux à enrichir...")

    try:
        for i, doc in enumerate(documents):
            # Skip si déjà enrichi
            if "Synopsis" in doc["contenu"]:
                continue

            description = fetch_description(doc["metadata"]["rawg_id"])
            if description:
                doc["contenu"] += f"\nSynopsis : {description}"
                enriched += 1

            if i % 100 == 0:
                with open(PICKLE_PATH, "wb") as f:
                    pickle.dump(documents, f)
                print(f"  [{i}/{total}] — {enriched} synopsis récupérés, pickle sauvegardé.")

            time.sleep(RATE_LIMIT_DELAY)

    except KeyboardInterrupt:
        print(f"\nInterruption — {enriched} synopsis ajoutés.")

    with open(PICKLE_PATH, "wb") as f:
        pickle.dump(documents, f)
    print(f"Terminé — {enriched}/{total} jeux enrichis.")


if __name__ == "__main__":
    enrich_pickle()