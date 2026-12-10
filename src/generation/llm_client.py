import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError

load_dotenv(override=True)

class GeminiLLMClient:
    def __init__(self, model_name: str | None = None):
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY or .env dosyasında bulunamadı.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name or os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

    def generate(self, system_prompt:str , user_prompt: str, temperature: float = 0.0, max_retries: int= 5) -> str:
        """System ve user prompt ile deterministik (temperature=0.0) cevap üretir."""
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model= self.model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temperature,
                    ),
                )
                return (response.text or "").strip()
            except (ClientError, ServerError) as e:
                code = getattr(e, "code", None)
                is_retryable = code in (429, 500, 503, 504) or any(
                    s in str(e) for s in ("429", "503", "UNAVAILABLE")
                )
                if is_retryable and attempt < max_retries - 1:
                    wait_time = 20 * (attempt + 1)
                    print(
                        f"[LLM Retry] {code or 'Geçici'} hatası alındı, {wait_time} sn bekleniyor "
                        f"(deneme {attempt + 1}/{max_retries})..."
                    )
                    time.sleep(wait_time)
                else:
                    raise
        return ""