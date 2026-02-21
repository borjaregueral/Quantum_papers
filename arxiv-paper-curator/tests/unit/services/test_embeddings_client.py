import pytest

from src.services.embeddings.jina_client import JinaEmbeddingsClient


class TestJinaEmbeddingsClientOffline:
    """Ensure offline fallback behaves deterministically when no API key is provided."""

    @pytest.mark.asyncio
    async def test_embed_passages_offline_deterministic(self):
        client = JinaEmbeddingsClient(api_key="")

        texts = ["quantum finance rocks", "quantum finance rocks"]
        embeddings = await client.embed_passages(texts)

        assert len(embeddings) == 2
        assert len(embeddings[0]) == 1024
        assert embeddings[0] == embeddings[1]

    @pytest.mark.asyncio
    async def test_embed_query_offline(self):
        client = JinaEmbeddingsClient(api_key=None)

        embedding = await client.embed_query("test query")

        assert len(embedding) == 1024
        # Ensure values are within expected range
        assert all(-1.0 <= value <= 1.0 for value in embedding)
