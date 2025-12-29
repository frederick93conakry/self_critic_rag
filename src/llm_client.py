from typing import Optional, Dict, Any
import logging
import os

logger = logging.getLogger(__name__)

try:
    from transformers import pipeline
    _HAS_TRANSFORMERS = True
except Exception:
    _HAS_TRANSFORMERS = False

try:
    from openai import OpenAI
    _HAS_OPENAI = True
except Exception:
    _HAS_OPENAI = False


class LLMClient:
    """
    LLMClient = Génération de la réponse finale

    Backends supportés :
    - HuggingFace (FLAN-T5)
    - OpenAI (GPT-3.5 / GPT-4o)
    """

    def __init__(
        self,
        backend: str,
        model: str,
        device: int = -1,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
    ):
        self.backend = backend
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

        logger.info(f"Initialisation LLM ({backend}) : {model}")

        if backend == "hf":
            if not _HAS_TRANSFORMERS:
                raise RuntimeError("transformers n'est pas installé")

            self._pipe = pipeline(
                task="text2text-generation",
                model=model,
                device=device,
            )

        elif backend == "openai":
            if not _HAS_OPENAI:
                raise RuntimeError("openai n'est pas installé")

            self._client = OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY")
            )

        else:
            raise ValueError(f"Backend LLM inconnu : {backend}")

    # --------------------------------------------------

    @classmethod
    def from_env(cls) -> "LLMClient":
        backend = os.environ.get("LLM_BACKEND", "openai")

        if backend == "hf":
            model = os.environ.get("HF_LLM_MODEL", "google/flan-t5-base")
            return cls(backend="hf", model=model)

        model = os.environ.get("OPENAI_MODEL", "gpt-3.5-turbo")
        return cls(
            backend="openai",
            model=model,
        )

    # --------------------------------------------------

    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        max_new_tokens = max_new_tokens or self.max_new_tokens
        temperature = temperature if temperature is not None else self.temperature

        if self.backend == "hf":
            out = self._pipe(
                prompt,
                max_new_tokens=max_new_tokens,
            )
            return out[0]["generated_text"].strip()

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Tu es un assistant précis. "
                        "Réponds uniquement à partir du contexte fourni. "
                        
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=temperature,
            max_tokens=max_new_tokens,
        )

        return response.choices[0].message.content.strip()

    # --------------------------------------------------

    def info(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model,
        }
