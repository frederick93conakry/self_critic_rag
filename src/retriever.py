# src/retriever.py
from typing import List, Tuple, Optional, Dict, Any

from src.embeddings import EmbeddingClient
from src.vector_index import FaissIndex


class Retriever:
    """
    Retriever = ORCHESTRATEUR

    - Ne segmente PAS
    - Ne lit PAS de documents
    - Délègue :
        - embeddings -> EmbeddingClient
        - recherche vectorielle -> FaissIndex
    """

    def __init__(
        self,
        embedder: EmbeddingClient,
        index: FaissIndex,
    ):
        self.embedder = embedder
        self.index = index

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_chunks(
        self,
        chunks: List[str],
        ids: Optional[List[str]] = None,
        metadatas: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> None:
        if not chunks:
            return

        if ids is None:
            ids = [str(i) for i in range(len(chunks))]

        if len(ids) != len(chunks):
            raise ValueError("ids and chunks must have same length")

        vectors = self.embedder.embed(chunks)
        self.index.add(ids=ids, vectors=vectors, metadatas=metadatas)

    # ------------------------------------------------------------------
    # Recherche
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Tuple[str, float, Optional[Dict[str, Any]]]]:
        """
        Recherche vectorielle tolérante :
        - retourne TOUJOURS des candidats si l'index n'est pas vide
        - ne filtre PAS agressivement
        """
        if not query:
            return []

        # Embedding de la requête
        query_vec = self.embedder.embed([query])

        # On demande PLUS que top_k pour laisser ContextBuilder décider
        k_search = max(top_k * 3, top_k)

        results = self.index.search(query_vec, k=k_search)

        if not results:
            return []

        # results = List[List[(id, score, metadata)]]
        candidates = results[0]

        # Sécurité : si FAISS renvoie moins que demandé
        if len(candidates) < top_k:
            return candidates

        return candidates[:k_search]
