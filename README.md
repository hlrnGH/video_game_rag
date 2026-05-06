# RAG Jeux Vidéo — RAWG + Groq

Assistant de recommandation de jeux vidéo basé sur un pipeline RAG (Retrieval-Augmented Generation).

## Stack

- **RAWG API** — source de données (jeux, genres, plateformes, notes)
- **sentence-transformers** — génération des embeddings en local
- **ChromaDB** — base vectorielle persistée sur disque
- **Groq** — génération de réponses via LLaMA 3.3 70B
- **Streamlit** — interface utilisateur

## Prérequis

- Python 3.11
- Clé API RAWG : rawg.io/apiv2
- Clé API Groq : console.groq.com

## Installation

```bash
python -m venv venv
source venv/bin/activate  # Mac / Linux
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

## Configuration

Créez un fichier `.env` à la racine :
RAWG_API_KEY=votre_clé_rawg
GROQ_API_KEY=votre_clé_groq


`.gitignore` recommandé :
.env
data/
chroma_db/


## Utilisation

### Indexation

```bash
python main.py --mode index
```

Récupère les jeux depuis RAWG, applique le chunking, et indexe dans ChromaDB.
Si la base est déjà peuplée, ne fait rien (idempotent).
Si le pickle existe déjà, l'API RAWG n'est pas retappée.

### Chat (CLI)

```bash
python main.py --mode chat
```

### Interface web

```bash
streamlit run app.py
```

### Refresh complet

```bash
python main.py --mode refresh
```

Supprime le pickle et ChromaDB puis relance l'indexation depuis zéro.

---

## Fonctionnement théorique

### Pipeline d'indexation

Les données RAWG (titre, genres, plateformes, note, date) sont converties en texte
puis découpées en chunks par `chunking.py`. Chaque chunk est encodé en vecteur
dense par le modèle `all-MiniLM-L6-v2` (384 dimensions) via sentence-transformers.
Ces vecteurs sont persistés dans ChromaDB avec leurs métadonnées associées.

### Chunking

Chaque document (un jeu) est découpé en morceaux de 300 caractères maximum
avec un chevauchement de 50 caractères entre chunks consécutifs. La coupure
est prioritairement effectuée sur les sauts de ligne, puis sur les espaces,
pour préserver la cohérence sémantique des blocs.

### Recherche vectorielle

À chaque question, celle-ci est encodée avec le même modèle d'embedding.
ChromaDB calcule la similarité cosinus entre le vecteur de la question
et l'ensemble des vecteurs indexés, et retourne les 10 chunks les plus proches.

### Génération

Les 10 chunks pertinents sont injectés dans le prompt système défini dans
`context.txt`, puis envoyés à Groq avec la question de l'utilisateur.
Le LLM génère une réponse argumentée en se basant prioritairement sur
le contexte fourni.

### Idempotence

Deux mécanismes garantissent qu'aucune opération coûteuse n'est répétée inutilement :
le pickle sauvegarde les documents bruts RAWG après la première récupération API,
et ChromaDB vérifie que la collection est vide avant toute indexation.
En cas d'interruption pendant la récupération RAWG, le pickle est sauvegardé
par batch à chaque page pour ne pas perdre les données déjà récupérées.
