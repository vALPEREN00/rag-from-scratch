import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError

load_dotenv(override=True)


class GeminiEmbedder:
    def __init__(self, model_name: str | None = None):
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY .env dosyasında bulunamadı.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 20,
        max_retries: int = 5,
    ) -> list[list[float]]:
        """Metin listesini rate-limit korumalı batch'ler halinde vektörlere çevirir."""
        all_embeddings: list[list[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            for attempt in range(max_retries):
                try:
                    response = self.client.models.embed_content(
                        model=self.model_name,
                        contents=batch,
                    )
                    all_embeddings.extend([emb.values for emb in response.embeddings])
                    break
                except ClientError as e:
                    is_rate_limit = getattr(e, "code", None) == 429 or "429" in str(e)
                    if is_rate_limit and attempt < max_retries - 1:
                        wait_time = 25 * (attempt + 1)
                        print(
                            f"[Rate Limit] 429 alındı, {wait_time} sn bekleniyor "
                            f"(deneme {attempt + 1}/{max_retries})..."
                        )
                        time.sleep(wait_time)
                    else:
                        raise

            if i + batch_size < len(texts):
                time.sleep(1.5)

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """Tek bir kullanıcı sorusunu vektöre çevirir."""
        return self.embed_texts([query])[0]