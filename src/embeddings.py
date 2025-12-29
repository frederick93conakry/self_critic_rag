# src/embeddings.py
from typing import List, Literal, Optional
import hashlib

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore


class EmbeddingClient:
    """
    EmbeddingClient = TEXTE (chunks) → VECTEURS

    - Ne fait QUE de l'embedding
    - Suppose que le texte est déjà segmenté
    - Ne lit PAS de fichiers
    - Ne segmente PAS
    - Ne fait PAS d'indexation

    provider:
      - "hf"     : sentence-transformers
      - "openai" : OpenAI embeddings API
      - "dummy"  : embeddings factices (tests)
    """

    def __init__(
        self,
        provider: Literal["hf", "openai", "dummy"] = "hf",
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
        normalize: bool = True,
        hf_device: str = "cpu",
    ):
        self.provider = provider
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self.hf_device = hf_device

        self._model = None
        self._dim: Optional[int] = None

        if self.provider == "hf":
            self._init_hf()

        elif self.provider == "openai":
            self._init_openai()

        elif self.provider == "dummy":
            self._init_dummy()

        else:
            raise ValueError(f"Unknown embedding provider: {self.provider}")

    # ------------------------------------------------------------------
    # Initialisation des backends
    # ------------------------------------------------------------------

    def _init_hf(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required. Install with: pip install sentence-transformers"
            ) from exc

        self._model = SentenceTransformer(self.model_name, device=self.hf_device)
        self._dim = self._model.get_sentence_embedding_dimension()

    def _init_openai(self) -> None:
        try:
            import openai  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "openai package is required. Install with: pip install openai"
            ) from exc
        # dimension inconnue avant le premier appel

    def _init_dummy(self) -> None:
        if np is None:
            raise RuntimeError("numpy is required for dummy embeddings")

    # ------------------------------------------------------------------
    # API publique
    # ------------------------------------------------------------------

    def embed(self, chunks: List[str]) -> List[List[float]]:
        """
        Transforme une liste de CHUNKS (textes) en embeddings.

        Entrée :
            chunks : List[str]

        Sortie :
            embeddings : List[List[float]]
        """
        if not chunks:
            return []

        if self.provider == "hf":
            return self._embed_hf(chunks)

        if self.provider == "openai":
            return self._embed_openai(chunks)

        if self.provider == "dummy":
            return self._embed_dummy(chunks)

        raise RuntimeError("Invalid embedding provider")

    # ------------------------------------------------------------------
    # Implémentations
    # ------------------------------------------------------------------

    def _embed_hf(self, chunks: List[str]) -> List[List[float]]:
        assert self._model is not None

        embeddings = self._model.encode(
            chunks,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        ).tolist()

        return self._l2_normalize(embeddings) if self.normalize else embeddings

    def _embed_openai(self, chunks: List[str]) -> List[List[float]]:
        import openai

        vectors: List[List[float]] = []

        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i : i + self.batch_size]
            response = openai.Embedding.create(
                model=self.model_name,
                input=batch,
            )
            for item in response["data"]:
                vectors.append(item["embedding"])

        return self._l2_normalize(vectors) if self.normalize else vectors

    def _embed_dummy(self, chunks: List[str]) -> List[List[float]]:
        assert np is not None

        dim = self._dim or 384
        vectors: List[List[float]] = []

        for text in chunks:
            h = hashlib.sha256(text.encode("utf-8")).digest()
            seed = int.from_bytes(h[:8], "little") & 0xFFFFFFFF
            rng = np.random.RandomState(seed)
            vec = rng.randn(dim).astype(float).tolist()
            vectors.append(vec)

        return self._l2_normalize(vectors) if self.normalize else vectors

    # ------------------------------------------------------------------
    # Utils
    # ------------------------------------------------------------------

    def _l2_normalize(self, vectors: List[List[float]]) -> List[List[float]]:
        if not vectors or np is None:
            return vectors

        arr = np.asarray(vectors, dtype=float)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return (arr / norms).tolist()
