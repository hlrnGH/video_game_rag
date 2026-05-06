CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Découpe un texte en chunks avec chevauchement.
    Priorité aux coupures sur les sauts de ligne, sinon sur les espaces.
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            chunks.append(text[start:].strip())
            break

        split_pos = text.rfind("\n", start, end)
        if split_pos == -1:
            split_pos = text.rfind(" ", start, end)
        if split_pos == -1:
            split_pos = end

        chunks.append(text[start:split_pos].strip())
        start = split_pos - overlap

    return [c for c in chunks if c]


def chunk_documents(documents: list[dict]) -> list[dict]:
    """
    Applique le chunking sur chaque document.
    Chaque chunk hérite des métadonnées du document parent.
    """
    chunked_documents = []

    for document in documents:
        chunks = chunk_text(document["contenu"])
        for i, chunk in enumerate(chunks):
            chunked_documents.append({
                "id": f"{document['id']}_chunk_{i}",
                "contenu": chunk,
                "metadata": document["metadata"]
            })

    print(f"{len(documents)} documents → {len(chunked_documents)} chunks.")
    return chunked_documents