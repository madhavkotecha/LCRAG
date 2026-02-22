"""CoRAG + LightRAG: Chain-of-Retrieval Augmented Generation with Graph-based RAG.

Integrates Microsoft's CoRAG (LMOps/corag) iterative retrieval agent with
HKUDS/LightRAG's knowledge graph retrieval, replacing CoRAG's flat E5 vector
search with LightRAG's dual-level entity/relation graph retrieval.
"""

from corag_lightrag.agent import CoRagLightRAGAgent, RagPath
from corag_lightrag.config import CoRAGLightRAGConfig
from corag_lightrag.prompts import (
    get_generate_subquery_prompt,
    get_generate_intermediate_answer_prompt,
    get_generate_final_answer_prompt,
)

__all__ = [
    "CoRagLightRAGAgent",
    "RagPath",
    "CoRAGLightRAGConfig",
    "get_generate_subquery_prompt",
    "get_generate_intermediate_answer_prompt",
    "get_generate_final_answer_prompt",
]
