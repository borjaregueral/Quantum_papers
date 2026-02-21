import logging
from typing import Any, AsyncGenerator, Dict, List, Optional

from openai import AsyncOpenAI
from src.config import Settings
from src.services.llm.prompts import RAGPromptBuilder

logger = logging.getLogger(__name__)


class OpenAIClient:
    """Async OpenAI client wrapper that mirrors the interface used by the API routers."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = AsyncOpenAI(
            api_key=settings.openai.api_key,
            base_url=settings.openai.api_base,
        )
        self.default_model = settings.openai.model
        self.temperature = settings.openai.temperature
        self.prompt_builder = RAGPromptBuilder()

    async def health_check(self) -> Dict[str, str]:
        try:
            await self.client.models.list()
            return {"status": "healthy", "message": "OpenAI reachable"}
        except Exception as exc:  # pragma: no cover - network errors
            logger.error("OpenAI health check failed: %s", exc)
            return {"status": "unhealthy", "message": str(exc)}

    async def generate_rag_answer(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        model: Optional[str] = None,
        prompt_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        llm_model = model or self.default_model
        user_prompt = prompt_override or self.prompt_builder.create_rag_prompt(query, chunks, include_system_prompt=False)

        response = await self.client.chat.completions.create(
            model=llm_model,
            messages=[
                {"role": "system", "content": self.prompt_builder.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
        )

        message = response.choices[0].message
        content = _normalize_content(message.content)

        sources = []
        seen = set()
        for chunk in chunks:
            arxiv_id = chunk.get("arxiv_id")
            if arxiv_id:
                arxiv_id_clean = arxiv_id.split("v")[0] if "v" in arxiv_id else arxiv_id
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id_clean}.pdf"
                if pdf_url not in seen:
                    seen.add(pdf_url)
                    sources.append(pdf_url)

        return {
            "answer": content,
            "sources": sources,
            "confidence": "medium",
            "citations": sources[:5],
        }

    async def generate_rag_answer_stream(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        model: str = "",
        prompt_override: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        llm_model = model or self.default_model
        user_prompt = prompt_override or self.prompt_builder.create_rag_prompt(query, chunks, include_system_prompt=False)

        stream = await self.client.chat.completions.create(
            model=llm_model,
            messages=[
                {"role": "system", "content": self.prompt_builder.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            stream=True,
        )

        accumulated = ""
        async for chunk in stream:
            for choice in chunk.choices:
                delta = _normalize_content(choice.delta.content)
                if delta:
                    accumulated += delta
                    yield {"response": delta}
                if choice.finish_reason in {"stop", "length"}:
                    yield {"answer": accumulated, "done": True}


def _normalize_content(content: Any) -> str:
    if isinstance(content, list):
        return "".join([c.get("text", "") if isinstance(c, dict) else str(c) for c in content])
    if content is None:
        return ""
    return str(content)
