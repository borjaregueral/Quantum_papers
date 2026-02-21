from src.config import Settings, get_settings
from src.services.llm.openai_client import OpenAIClient


_cached_client: OpenAIClient | None = None


def make_openai_client(settings: Settings | None = None) -> OpenAIClient:
    """Return a singleton OpenAI client so startup only instantiates once."""
    global _cached_client

    if _cached_client is not None:
        return _cached_client

    resolved_settings = settings or get_settings()
    _cached_client = OpenAIClient(resolved_settings)
    return _cached_client
