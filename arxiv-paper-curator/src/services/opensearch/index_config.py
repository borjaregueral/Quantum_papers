"""Backward-compatible re-export for legacy notebook imports.

Week 3 notebooks still reference ``src.services.opensearch.index_config``
which previously exposed ``ARXIV_PAPERS_INDEX`` and ``ARXIV_PAPERS_MAPPING``.
Week 4+ consolidated the config into ``index_config_hybrid`` with chunk-based
indices. To avoid breaking the notebooks we re-export the hybrid constants
under the original names.
"""

from .index_config_hybrid import (  # noqa: F401
    ARXIV_PAPERS_CHUNKS_INDEX,
    ARXIV_PAPERS_CHUNKS_MAPPING,
    HYBRID_RRF_PIPELINE,
)

ARXIV_PAPERS_INDEX = ARXIV_PAPERS_CHUNKS_INDEX
ARXIV_PAPERS_MAPPING = ARXIV_PAPERS_CHUNKS_MAPPING

__all__ = [
    "ARXIV_PAPERS_INDEX",
    "ARXIV_PAPERS_MAPPING",
    "HYBRID_RRF_PIPELINE",
    "ARXIV_PAPERS_CHUNKS_INDEX",
    "ARXIV_PAPERS_CHUNKS_MAPPING",
]
