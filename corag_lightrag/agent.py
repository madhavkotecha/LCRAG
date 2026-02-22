"""CoRAG agent adapted to use LightRAG as the retrieval backend.

Ported from microsoft/LMOps/corag/src/agent/corag_agent.py.
Key changes:
  - Replaces E5 vector search (search_by_http) with LightRAG graph retrieval
  - Replaces VllmClient with any async LLM function (OpenAI, Ollama, etc.)
  - All methods are async to match LightRAG's async API
  - Path scoring uses LLM-based evaluation instead of vLLM logprobs
"""

import re
import asyncio
import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Callable, Any

from lightrag import LightRAG, QueryParam

from corag_lightrag.config import CoRAGLightRAGConfig
from corag_lightrag.prompts import (
    get_generate_subquery_prompt,
    get_generate_intermediate_answer_prompt,
    get_generate_final_answer_prompt,
)

logger = logging.getLogger("corag_lightrag")


# ---------------------------------------------------------------------------
# Data structures (from LMOps/corag/src/agent/agent_utils.py)
# ---------------------------------------------------------------------------

@dataclass
class RagPath:
    """A single retrieval chain. Mirrors the original CoRAG RagPath."""

    query: str
    past_subqueries: List[str] = field(default_factory=list)
    past_subanswers: List[str] = field(default_factory=list)
    # Instead of doc_ids, we store LightRAG's structured retrieval data per step
    past_retrieval_data: List[Dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_subquery(subquery: str) -> str:
    """Normalize sub-query text. From LMOps/corag/src/agent/corag_agent.py."""
    subquery = subquery.strip()
    if subquery.startswith('"') and subquery.endswith('"'):
        subquery = subquery[1:-1]
    if subquery.startswith("Intermediate query"):
        subquery = re.sub(r"^Intermediate query \d+: ", "", subquery)
    return subquery


def _format_lightrag_context(retrieval_data: Dict[str, Any]) -> List[str]:
    """Convert LightRAG's structured retrieval output into document strings
    suitable for CoRAG's intermediate answer prompt."""
    documents = []

    data = retrieval_data.get("data", {})

    # Entities
    for entity in data.get("entities", []):
        name = entity.get("entity_name", "")
        etype = entity.get("entity_type", "")
        desc = entity.get("description", "")
        if desc:
            documents.append(f"[Entity: {name} ({etype})]\n{desc}")

    # Relationships
    for rel in data.get("relationships", []):
        src = rel.get("src_id", "")
        tgt = rel.get("tgt_id", "")
        desc = rel.get("description", "")
        kw = rel.get("keywords", "")
        if desc:
            documents.append(f"[Relation: {src} -> {tgt} ({kw})]\n{desc}")

    # Chunks (raw text)
    for chunk in data.get("chunks", []):
        content = chunk.get("content", "")
        if content:
            documents.append(content)

    return documents


def _messages_to_prompt(messages: List[Dict]) -> str:
    """Convert chat messages to a single prompt string for LLM functions
    that expect a flat prompt (like LightRAG's llm_model_func)."""
    parts = []
    for msg in messages:
        parts.append(msg["content"])
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Main agent
# ---------------------------------------------------------------------------

class CoRagLightRAGAgent:
    """CoRAG agent that uses LightRAG's knowledge graph for retrieval.

    This replaces the original CoRagAgent's architecture:
      Original: VllmClient (LLM) + E5Searcher (flat vector search over Wikipedia)
      This:     Any async LLM func + LightRAG (knowledge graph + vector retrieval)

    The iterative chain-of-retrieval logic (sample_path, best_of_n, tree_search)
    is preserved from the original CoRAG implementation.
    """

    def __init__(
        self,
        rag: LightRAG,
        llm_func: Callable,
        config: CoRAGLightRAGConfig | None = None,
    ):
        """
        Args:
            rag: An initialized LightRAG instance (call await rag.initialize_storages() first).
            llm_func: Async LLM function matching LightRAG's signature:
                      async def llm_func(prompt, system_prompt=None, history_messages=[], **kwargs) -> str
            config: Configuration. Uses defaults if not provided.
        """
        self.rag = rag
        self.llm_func = llm_func
        self.config = config or CoRAGLightRAGConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def aquery(self, query: str, config: CoRAGLightRAGConfig | None = None) -> Tuple[str, RagPath]:
        """Run a full CoRAG query: build retrieval chain + generate final answer.

        Returns:
            Tuple of (final_answer, rag_path)
        """
        cfg = config or self.config
        path = await self._decode(query, cfg)
        answer = await self._generate_final_answer(path, cfg)
        return answer, path

    def query(self, query: str, config: CoRAGLightRAGConfig | None = None) -> Tuple[str, RagPath]:
        """Synchronous wrapper."""
        return asyncio.run(self.aquery(query, config))

    async def ainsert(self, text, **kwargs):
        """Insert documents into LightRAG."""
        await self.rag.ainsert(text, **kwargs)

    def insert(self, text, **kwargs):
        """Synchronous insert."""
        self.rag.insert(text, **kwargs)

    # ------------------------------------------------------------------
    # Decoding strategies (from LMOps/corag/src/agent/corag_agent.py)
    # ------------------------------------------------------------------

    async def _decode(self, query: str, cfg: CoRAGLightRAGConfig) -> RagPath:
        """Route to the appropriate decoding strategy."""
        if cfg.decode_strategy == "greedy":
            return await self._sample_path(query, cfg, temperature=0.0)
        elif cfg.decode_strategy == "best_of_n":
            return await self._best_of_n(query, cfg)
        elif cfg.decode_strategy == "tree_search":
            return await self._tree_search(query, cfg)
        else:
            raise ValueError(f"Invalid decode strategy: {cfg.decode_strategy}")

    async def _sample_path(
        self,
        query: str,
        cfg: CoRAGLightRAGConfig,
        temperature: float | None = None,
        past_subqueries: List[str] | None = None,
        past_subanswers: List[str] | None = None,
        past_retrieval_data: List[Dict] | None = None,
    ) -> RagPath:
        """Build a single retrieval chain by iteratively generating sub-queries.

        Mirrors CoRagAgent.sample_path from the original implementation.
        """
        past_subqueries = list(past_subqueries or [])
        past_subanswers = list(past_subanswers or [])
        past_retrieval_data = list(past_retrieval_data or [])
        temp = temperature if temperature is not None else cfg.sample_temperature

        subquery_temp = temp
        num_llm_calls = 0
        max_num_llm_calls = 4 * (cfg.max_path_length - len(past_subqueries))

        while len(past_subqueries) < cfg.max_path_length and num_llm_calls < max_num_llm_calls:
            num_llm_calls += 1

            # Generate next sub-query
            messages = get_generate_subquery_prompt(
                query=query,
                past_subqueries=past_subqueries,
                past_subanswers=past_subanswers,
                task_desc=cfg.task_desc,
            )
            subquery = await self._call_llm(messages, temperature=subquery_temp, max_tokens=cfg.max_tokens_subquery)
            subquery = _normalize_subquery(subquery)

            # Skip duplicates (bump temperature like original)
            if subquery in past_subqueries:
                subquery_temp = max(subquery_temp, 0.7)
                continue

            subquery_temp = temp

            # Retrieve from LightRAG and generate intermediate answer
            subanswer, retrieval_data = await self._get_subanswer(subquery, cfg)

            past_subqueries.append(subquery)
            past_subanswers.append(subanswer)
            past_retrieval_data.append(retrieval_data)

            logger.info(f"Step {len(past_subqueries)}: '{subquery}' -> '{subanswer[:100]}...'")

        return RagPath(
            query=query,
            past_subqueries=past_subqueries,
            past_subanswers=past_subanswers,
            past_retrieval_data=past_retrieval_data,
        )

    async def _best_of_n(self, query: str, cfg: CoRAGLightRAGConfig) -> RagPath:
        """Sample N paths, return the best one.

        Mirrors CoRagAgent.best_of_n from the original implementation.
        First path uses greedy (temperature=0), rest use sample_temperature.
        """
        paths: List[RagPath] = []
        for idx in range(cfg.best_n):
            temp = 0.0 if idx == 0 else cfg.sample_temperature
            path = await self._sample_path(query, cfg, temperature=temp)
            paths.append(path)

        scores = [await self._eval_single_path(p, cfg) for p in paths]
        # Lower score = better (following original convention)
        best_idx = scores.index(min(scores))
        return paths[best_idx]

    async def _tree_search(self, query: str, cfg: CoRAGLightRAGConfig) -> RagPath:
        """Tree search with beam pruning.

        Mirrors CoRagAgent._search (tree_search) from the original implementation.
        """
        candidates = [RagPath(query=query)]

        for step in range(cfg.max_path_length):
            new_candidates: List[RagPath] = []

            for candidate in candidates:
                # Sample multiple sub-queries for branching
                new_subqueries = await self._sample_subqueries(
                    query=query,
                    past_subqueries=deepcopy(candidate.past_subqueries),
                    past_subanswers=deepcopy(candidate.past_subanswers),
                    n=cfg.tree_expand_size,
                    cfg=cfg,
                )

                for subquery in new_subqueries:
                    new_candidate = deepcopy(candidate)
                    subanswer, retrieval_data = await self._get_subanswer(subquery, cfg)
                    new_candidate.past_subqueries.append(subquery)
                    new_candidate.past_subanswers.append(subanswer)
                    new_candidate.past_retrieval_data.append(retrieval_data)
                    new_candidates.append(new_candidate)

            if len(new_candidates) > cfg.tree_beam_size:
                # Score candidates with rollouts and prune
                scores = []
                for path in new_candidates:
                    score = await self._eval_state_with_rollouts(
                        path, cfg, num_rollouts=cfg.tree_num_rollouts
                    )
                    scores.append(score)

                # Lower scores are better (original convention)
                paired = sorted(zip(scores, new_candidates), key=lambda x: x[0])
                new_candidates = [c for _, c in paired[: cfg.tree_beam_size]]

            candidates = new_candidates

        return candidates[0] if candidates else RagPath(query=query)

    # ------------------------------------------------------------------
    # Retrieval: LightRAG replaces E5 search
    # ------------------------------------------------------------------

    async def _get_subanswer(
        self, subquery: str, cfg: CoRAGLightRAGConfig
    ) -> Tuple[str, Dict[str, Any]]:
        """Retrieve from LightRAG for a sub-query, then generate intermediate answer.

        This replaces the original _get_subanswer_and_doc_ids which used:
          1. search_by_http (E5 vector search) -> doc_ids
          2. corpus lookup -> document texts
          3. LLM call -> intermediate answer

        Now:
          1. LightRAG aquery_data -> entities, relations, chunks from knowledge graph
          2. Format as documents
          3. LLM call -> intermediate answer
        """
        # Retrieve structured data from LightRAG's knowledge graph
        param = QueryParam(
            mode=cfg.retrieval_mode,
            only_need_context=True,
            top_k=cfg.top_k,
        )
        retrieval_data = await self.rag.aquery_data(subquery, param=param)

        # Convert LightRAG's structured output to document strings
        documents = _format_lightrag_context(retrieval_data)

        if not documents:
            return "No relevant information found", retrieval_data

        # Generate intermediate answer using CoRAG's original prompt
        messages = get_generate_intermediate_answer_prompt(
            subquery=subquery,
            documents=documents,
        )
        subanswer = await self._call_llm(
            messages, temperature=0.0, max_tokens=cfg.max_tokens_intermediate
        )

        return subanswer, retrieval_data

    # ------------------------------------------------------------------
    # Final answer generation
    # ------------------------------------------------------------------

    async def _generate_final_answer(
        self, path: RagPath, cfg: CoRAGLightRAGConfig
    ) -> str:
        """Generate the final answer from the complete retrieval chain.

        Mirrors CoRagAgent.generate_final_answer.
        """
        messages = get_generate_final_answer_prompt(
            query=path.query,
            past_subqueries=path.past_subqueries or [],
            past_subanswers=path.past_subanswers or [],
            task_desc=cfg.task_desc,
        )
        return await self._call_llm(
            messages, temperature=0.0, max_tokens=cfg.max_tokens_final
        )

    # ------------------------------------------------------------------
    # Path scoring (adapted from original logprob-based scoring)
    # ------------------------------------------------------------------

    async def _eval_single_path(self, path: RagPath, cfg: CoRAGLightRAGConfig) -> float:
        """Score a path. Lower is better.

        The original uses vLLM prompt logprobs of "No relevant information found"
        given the chain as context. We approximate this with an LLM-based scoring
        since we don't have access to logprobs in all LLM backends.
        """
        chain_docs = [
            f"Q: {q}\nA: {a}"
            for q, a in zip(path.past_subqueries, path.past_subanswers)
        ]
        messages = get_generate_intermediate_answer_prompt(
            subquery=path.query,
            documents=chain_docs,
        )
        prompt = _messages_to_prompt(messages)
        score_prompt = (
            f"{prompt}\n\nRate how well the above information answers the query "
            f"on a scale of 1-10 (10=perfect). Output ONLY the number."
        )
        result = await self.llm_func(score_prompt, temperature=0.0)
        try:
            # Invert: higher LLM score = lower (better) internal score
            return -float(result.strip().split()[0])
        except (ValueError, IndexError):
            return 0.0

    async def _eval_state_with_rollouts(
        self, path: RagPath, cfg: CoRAGLightRAGConfig, num_rollouts: int = 2
    ) -> float:
        """Evaluate a partial path by doing rollouts and scoring.

        Mirrors CoRagAgent._eval_state_without_answer.
        """
        if num_rollouts <= 0:
            return await self._eval_single_path(path, cfg)

        rollout_scores = []
        for _ in range(num_rollouts):
            rollout_path = await self._sample_path(
                query=path.query,
                cfg=cfg,
                temperature=cfg.sample_temperature,
                past_subqueries=deepcopy(path.past_subqueries),
                past_subanswers=deepcopy(path.past_subanswers),
                past_retrieval_data=deepcopy(path.past_retrieval_data),
            )
            score = await self._eval_single_path(rollout_path, cfg)
            rollout_scores.append(score)

        return sum(rollout_scores) / len(rollout_scores)

    # ------------------------------------------------------------------
    # Sub-query sampling (for tree search branching)
    # ------------------------------------------------------------------

    async def _sample_subqueries(
        self,
        query: str,
        past_subqueries: List[str],
        past_subanswers: List[str],
        n: int,
        cfg: CoRAGLightRAGConfig,
    ) -> List[str]:
        """Generate n diverse sub-queries for tree search branching.

        The original uses vLLM's n parameter for parallel sampling.
        We simulate this with multiple LLM calls at higher temperature.
        """
        tasks = []
        for _ in range(int(1.5 * n)):
            messages = get_generate_subquery_prompt(
                query=query,
                past_subqueries=past_subqueries,
                past_subanswers=past_subanswers,
                task_desc=cfg.task_desc,
            )
            tasks.append(
                self._call_llm(messages, temperature=cfg.sample_temperature, max_tokens=cfg.max_tokens_subquery)
            )

        results = await asyncio.gather(*tasks)
        subqueries = list(set(_normalize_subquery(r) for r in results))[:n]
        return subqueries

    # ------------------------------------------------------------------
    # LLM call helper
    # ------------------------------------------------------------------

    async def _call_llm(self, messages: List[Dict], **kwargs) -> str:
        """Call the LLM function, converting chat messages to a flat prompt."""
        prompt = _messages_to_prompt(messages)
        return await self.llm_func(prompt, **kwargs)
