# src/main.py
import logging
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.extractor import DocumentExtractor
from src.segmenter import TextSegmenter
from src.embeddings import EmbeddingClient
from src.vector_index import FaissIndex
from src.retriever import Retriever
from src.context_builder import ContextBuilder
from src.llm_client import LLMClient
from src.rag import RAG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_RAW = Path("data/raw")
INDEX_PATH = Path("data/index")  # -> data/index.faiss + data/index.meta.pkl

# -------------------------
# Helpers
# -------------------------

def _index_exists() -> bool:
    return INDEX_PATH.with_suffix(".faiss").exists() and INDEX_PATH.with_suffix(".meta.pkl").exists()

def _load_or_create_index(dim: Optional[int] = None) -> FaissIndex:
    if _index_exists():
        return FaissIndex.load(str(INDEX_PATH))
    if dim is None:
        raise RuntimeError("Index absent et dim inconnue. Ajoute un document d'abord.")
    return FaissIndex(dim=dim, metric="cosine", index_type="Flat")

def _next_chunk_id(index: FaissIndex) -> int:
    # IDs actuels sont stockés dans index.ids (List[str]) :contentReference[oaicite:1]{index=1}
    # On prend "le prochain" comme len(ids). (Simple + robuste)
    return len(index.ids)

def _extract_text_from_file(path: Path) -> str:
    extractor = DocumentExtractor()
    text = extractor.extract(str(path))
    return text or ""

def _segment_text(text: str, source_name: str, chunk_size: int = 500, overlap: int = 50) -> List[Dict[str, Any]]:
    seg = TextSegmenter(strategy="chars", chunk_size=chunk_size, overlap=overlap, min_chunk_size=30)
    parts = seg.segment(text)  # List[str]
    chunks: List[Dict[str, Any]] = []
    for p in parts:
        p = (p or "").strip()
        if not p:
            continue
        chunks.append({"text": p, "source": source_name})
    return chunks

def _add_chunks_to_index(index: FaissIndex, chunks: List[Dict[str, Any]], embedder: EmbeddingClient) -> int:
    if not chunks:
        return 0

    texts = [c["text"] for c in chunks]
    vectors = embedder.embed(texts)

    start = _next_chunk_id(index)
    ids = [str(start + i) for i in range(len(chunks))]

    metadatas = [
        {
            "text": c["text"],         # IMPORTANT: ContextBuilder récupère metadata["text"]
            "source": c.get("source"), # nom du fichier
        }
        for c in chunks
    ]

    index.add(ids=ids, vectors=vectors, metadatas=metadatas)
    return len(chunks)

# -------------------------
# Index actions
# -------------------------

def add_document_incremental(file_path: str, chunk_size: int = 500, overlap: int = 50) -> None:
    src = Path(file_path).expanduser()

    if not src.exists():
        print("Fichier introuvable.")
        return
    if src.is_dir():
        print("Tu dois donner un fichier, pas un dossier.")
        return

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    dest = DATA_RAW / src.name
    shutil.copy(src, dest)
    print(f"Document ajouté : {dest}")

    # 1) Extraire/segmenter uniquement CE document
    text = _extract_text_from_file(dest)
    if not text.strip():
        print("Extraction vide (aucun texte).")
        return

    chunks = _segment_text(text, source_name=dest.name, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        print("Aucun chunk généré.")
        return

    # 2) Embedder
    embedder = EmbeddingClient(provider="hf")
    vectors = embedder.embed([chunks[0]["text"]])
    dim = len(vectors[0])

    # 3) Charger ou créer index, puis ajouter les chunks avec IDs qui continuent
    index = _load_or_create_index(dim=dim)
    added = _add_chunks_to_index(index, chunks, embedder)

    # 4) Sauver
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    index.save(str(INDEX_PATH))
    print(f"Index mis à jour (+{added} chunks). Total chunks = {len(index.ids)}")

def rebuild_index_full(chunk_size: int = 500, overlap: int = 50) -> None:
    """Optionnel: reconstruit tout depuis data/raw (utile si tu veux 'reset + rebuild')."""
    if not DATA_RAW.exists():
        print("data/raw n'existe pas.")
        return

    files = [p for p in DATA_RAW.iterdir() if p.is_file()]
    if not files:
        print("Aucun document dans data/raw.")
        return

    all_chunks: List[Dict[str, Any]] = []
    for f in files:
        text = _extract_text_from_file(f)
        if text.strip():
            all_chunks.extend(_segment_text(text, source_name=f.name, chunk_size=chunk_size, overlap=overlap))

    if not all_chunks:
        print("Aucun chunk (extractions vides).")
        return

    embedder = EmbeddingClient(provider="hf")
    vectors = embedder.embed([all_chunks[0]["text"]])
    dim = len(vectors[0])

    index = FaissIndex(dim=dim, metric="cosine", index_type="Flat")
    _add_chunks_to_index(index, all_chunks, embedder)
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    index.save(str(INDEX_PATH))
    print(f"Index reconstruit. Total chunks = {len(index.ids)}")

def reset_all() -> None:
    confirm = input("Supprimer TOUS les documents + index ? (oui/non) > ").strip().lower()
    if confirm != "oui":
        print("Annulé.")
        return

    if DATA_RAW.exists():
        shutil.rmtree(DATA_RAW)
    if INDEX_PATH.with_suffix(".faiss").exists():
        INDEX_PATH.with_suffix(".faiss").unlink()
    if INDEX_PATH.with_suffix(".meta.pkl").exists():
        INDEX_PATH.with_suffix(".meta.pkl").unlink()

    print("Reset terminé.")

# -------------------------
# Ask mode (interactif)
# -------------------------

def _make_rag(min_score: float = 0.25) -> RAG:
    if not _index_exists():
        raise RuntimeError("Aucun index. Ajoute un document d'abord (add).")

    index = FaissIndex.load(str(INDEX_PATH))
    embedder = EmbeddingClient(provider="hf")
    retriever = Retriever(embedder=embedder, index=index)

    # IMPORTANT: on filtre les résultats faibles via min_score (à implémenter dans ContextBuilder)
    cb = ContextBuilder(retriever=retriever)
    cb.min_score = min_score  # patch simple si tu ajoutes l'attribut (voir note plus bas)

    llm = LLMClient.from_env()
    return RAG(context_builder=cb, llm_client=llm)

def ask_loop() -> None:
    if not _index_exists():
        print("Aucun index disponible. Fais d'abord: add")
        return

    try:
        rag = _make_rag(min_score=0.25)
    except Exception as e:
        print(f"Impossible d'initialiser le RAG: {e}")
        return

    print("\nMode ASK (tape /back pour revenir au menu)")
    while True:
        q = input("Question > ").strip()
        if not q:
            continue
        if q.lower() in {"/back", "/exit", "back"}:
            break

        out = rag.answer(q, top_k=5, max_chars=1200)

        print("\n--- Réponse ---")
        print(out["answer"].strip())
        print()

# -------------------------
# Main CLI
# -------------------------

def main():
    print("\n=== Recherche dans la base de documents ===")
    print("Commandes : ajouter | Requête | initialiser | reconstruire | quitter\n")

    while True:
        cmd = input("Commande > ").strip().lower()

        if cmd == "ajouter":
            p = input("Chemin du document à ajouter > ").strip()
            add_document_incremental(p, chunk_size=500, overlap=50)

        elif cmd == "requête":
            ask_loop()

        elif cmd == "initialiser":
            reset_all()

        elif cmd == "reconstruire":
            rebuild_index_full(chunk_size=500, overlap=50)

        elif cmd in {"quitter", "quit"}:
            print("Au revoir 👋")
            break

        else:
            print("Commande inconnue. (ajouter | requête | initialiser | reconstruire | quitter)")

if __name__ == "__main__":
    main()
