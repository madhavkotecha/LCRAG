"""Configuration for CoRAG + LightRAG integration.

Mirrors the original CoRAG Arguments (LMOps/corag/src/config.py) but adapted
for LightRAG's retrieval backend instead of E5 + vLLM.
"""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class CoRAGLightRAGConfig:
    """Configuration controlling CoRAG's iterative retrieval over LightRAG."""

    # --- CoRAG chain parameters (from original config.py) ---

    # Maximum retrieval chain length (original: max_path_length)
    max_path_length: int = 6

    # Temperature for sampling sub-queries (original: sample_temperature)
    sample_temperature: float = 0.7

    # Decoding strategy (original: decode_strategy)
    decode_strategy: Literal["greedy", "best_of_n", "tree_search"] = "greedy"

    # Number of candidates for best-of-N (original: best_n)
    best_n: int = 4

    # Tree search: number of sub-queries to expand per node
    tree_expand_size: int = 4

    # Tree search: number of rollouts for state evaluation
    tree_num_rollouts: int = 2

    # Tree search: beam width
    tree_beam_size: int = 1

    # Max tokens for LLM sub-query generation
    max_tokens_subquery: int = 64

    # Max tokens for intermediate answer generation
    max_tokens_intermediate: int = 128

    # Max tokens for final answer generation
    max_tokens_final: int = 256

    # Max message length for truncation (original: max_len)
    max_message_length: int = 4096

    # --- LightRAG retrieval parameters ---

    # LightRAG query mode for sub-query retrieval
    retrieval_mode: Literal["local", "global", "hybrid", "mix", "naive"] = "hybrid"

    # Top-k for LightRAG retrieval
    top_k: int = 30

    # Whether to use only_need_context (get raw context) or full LLM answer from LightRAG
    use_lightrag_context_only: bool = True

    # Task description injected into CoRAG prompts
    task_desc: str = "answer complex questions using a knowledge graph"
