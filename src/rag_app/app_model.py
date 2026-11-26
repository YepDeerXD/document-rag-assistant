"""Desktop model policy; experimental CLI clients retain access to other installed models."""
from ollama_client import OllamaClient

APP_LLM_MODEL = "qwen3.5:4b"


class AppOllamaClient(OllamaClient):
    def models(self):
        return [APP_LLM_MODEL] if APP_LLM_MODEL in super().models() else []
