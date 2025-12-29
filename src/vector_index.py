# src/vector_index.py
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
import pickle

import numpy as np

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None  # type: ignore


class FaissIndex:
    """
    FaissIndex = VECTEURS → INDEX → RECHERCHE

    - Ne fait QUE de l'indexation vectorielle
    - Suppose que les embeddings sont déjà calculés
    - Ne segmente PAS
    - Ne fait PAS d'embedding
    - Ne lit PAS de documents

    metric:
        - "cosine"
        - "ip"
        - "l2"

    index_type:
        - "Flat"
        - "HNSW"
    """

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        index_type: str = "Flat",
    ):
        if faiss is None:
            raise RuntimeError(
                "faiss is required. Install with: pip install faiss-cpu (or faiss-gpu)"
            )

        if metric not in {"cosine", "ip", "l2"}:
            raise ValueError("metric must be one of: cosine, ip, l2")

        self.dim = dim
        self.metric = metric
        self.index_type = index_type

        metric_faiss = (
            faiss.METRIC_INNER_PRODUCT
            if metric in {"cosine", "ip"}
            else faiss.METRIC_L2
        )

        if index_type == "Flat":
            self.index = faiss.IndexFlat(dim, metric_faiss)

        elif index_type == "HNSW":
            # FAISS HNSW supports IP or L2
            self.index = faiss.IndexHNSWFlat(dim, 32)

        else:
            raise ValueError("Unsupported index_type (use Flat or HNSW)")

        # Mapping FAISS position -> user id / metadata
        self.ids: List[str] = []
        self.metadatas: List[Optional[Dict[str, Any]]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(
        self,
        ids: List[str],
        vectors: List[List[float]],
        metadatas: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> None:
        """
        Ajoute des vecteurs déjà calculés à l'index.

        ids        : identifiants utilisateurs (1 par vecteur)
        vectors    : embeddings (List[List[float]])
        metadatas  : métadonnées optionnelles
        """
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")

        if metadatas is not None and len(metadatas) != len(vectors):
            raise ValueError("metadatas must match vectors length")

        arr = np.asarray(vectors, dtype="float32")
        arr = self._prepare_vectors(arr)

        self.index.add(arr)
        self.ids.extend(ids)

        if metadatas is None:
            self.metadatas.extend([None] * len(ids))
        else:
            self.metadatas.extend(metadatas)

    def search(
        self,
        query_vectors: List[List[float]],
        k: int = 5,
    ) -> List[List[Tuple[str, float, Optional[Dict[str, Any]]]]]:
        """
        Recherche les k plus proches voisins pour chaque vecteur de requête.

        Retour :
            [
              [(id, score, metadata), ...],   # pour la requête 1
              [(id, score, metadata), ...],   # pour la requête 2
            ]
        """
        if not query_vectors:
            return []

        q = np.asarray(query_vectors, dtype="float32")
        q = self._prepare_vectors(q)

        distances, indices = self.index.search(q, k)

        results: List[List[Tuple[str, float, Optional[Dict[str, Any]]]]] = []
        n = len(self.ids)

        for d_row, i_row in zip(distances, indices):
            row: List[Tuple[str, float, Optional[Dict[str, Any]]]] = []
            for dist, idx in zip(d_row, i_row):
                if idx < 0 or idx >= n:
                    continue
                row.append((self.ids[idx], float(dist), self.metadatas[idx]))
            results.append(row)

        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Sauvegarde l'index FAISS + métadonnées.
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(p.with_suffix(".faiss")))

        with open(p.with_suffix(".meta.pkl"), "wb") as f:
            pickle.dump(
                {
                    "ids": self.ids,
                    "metadatas": self.metadatas,
                    "dim": self.dim,
                    "metric": self.metric,
                    "index_type": self.index_type,
                },
                f,
            )

    @classmethod
    def load(cls, path: str) -> "FaissIndex":
        """
        Recharge un index FAISS sauvegardé.
        """
        if faiss is None:
            raise RuntimeError(
                "faiss is required. Install with: pip install faiss-cpu (or faiss-gpu)"
            )

        p = Path(path)
        index = faiss.read_index(str(p.with_suffix(".faiss")))

        with open(p.with_suffix(".meta.pkl"), "rb") as f:
            meta = pickle.load(f)

        obj = cls(
            dim=meta["dim"],
            metric=meta["metric"],
            index_type=meta["index_type"],
        )

        obj.index = index
        obj.ids = meta["ids"]
        obj.metadatas = meta["metadatas"]

        return obj

    # ------------------------------------------------------------------
    # Utils
    # ------------------------------------------------------------------

    def _prepare_vectors(self, vectors: np.ndarray) -> np.ndarray:
        """
        Prépare les vecteurs pour FAISS (dtype + normalisation cosine).
        """
        if vectors.ndim != 2:
            raise ValueError("vectors must be a 2D array")

        vecs = vectors.astype("float32")

        if self.metric == "cosine":
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            vecs = vecs / norms

        return vecs
