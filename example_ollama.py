"""Example: CoRAG + LightRAG with Ollama (fully local, no API keys)."""

import os
import asyncio
import numpy as np
from lightrag import LightRAG
from lightrag.llm.ollama import ollama_model_complete, ollama_embed, _ollama_model_if_cache
from lightrag.utils import setup_logger, wrap_embedding_func_with_attrs

from corag_lightrag import CoRagLightRAGAgent, CoRAGLightRAGConfig

setup_logger("lightrag", level="INFO")
setup_logger("corag_lightrag", level="INFO")

WORKING_DIR = "./rag_storage_ollama"
os.makedirs(WORKING_DIR, exist_ok=True)

LLM_MODEL = "qwen2.5:7b"
EMBED_MODEL = "nomic-embed-text"


@wrap_embedding_func_with_attrs(embedding_dim=768, max_token_size=8192, model_name=EMBED_MODEL)
async def embedding_func(texts: list[str]) -> np.ndarray:
    return await ollama_embed.func(texts, embed_model=EMBED_MODEL)


async def llm_func(prompt, system_prompt=None, history_messages=[], **kwargs) -> str:
    """LLM function that works both inside LightRAG's pipeline and standalone.

    LightRAG internally passes hashing_kv, keyword_extraction, etc.
    CoRAG agent calls this directly with just prompt + temperature/max_tokens.
    We strip LightRAG-specific kwargs and remap Ollama-incompatible ones.
    """
    # Remove LightRAG-internal kwargs
    kwargs.pop("hashing_kv", None)
    kwargs.pop("keyword_extraction", None)
    kwargs.pop("_priority", None)

    # Ollama uses 'options' dict for temperature/num_ctx, not top-level kwargs
    temperature = kwargs.pop("temperature", None)
    max_tokens = kwargs.pop("max_tokens", None)
    options = kwargs.pop("options", {"num_ctx": 32768})
    if temperature is not None:
        options["temperature"] = temperature
    if max_tokens is not None:
        options["num_predict"] = max_tokens

    return await _ollama_model_if_cache(
        LLM_MODEL,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        options=options,
        **kwargs,
    )


async def main():
    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=llm_func,
        llm_model_name=LLM_MODEL,
        embedding_func=embedding_func,
    )
    await rag.initialize_storages()

    # Insert test document (A Christmas Carol by Charles Dickens)
    with open("test_document.txt", "r", encoding="utf-8") as f:
        await rag.ainsert(f.read())
    print("Document indexed into knowledge graph.\n")

    agent = CoRagLightRAGAgent(
        rag=rag,
        llm_func=llm_func,
        config=CoRAGLightRAGConfig(
            max_path_length=3,
            decode_strategy="greedy",
            retrieval_mode="mix",  # KG + vector retrieval
            task_desc="answer questions about A Christmas Carol by Charles Dickens",
        ),
    )

    question = "How did Scrooge's interactions with the three ghosts change his attitude toward Bob Cratchit and Tiny Tim?"
    print(f"Question: {question}\n")
    answer, path = await agent.aquery(question)
    print(f"Retrieval chain ({len(path.past_subqueries)} steps):")
    for i, (sq, sa) in enumerate(zip(path.past_subqueries, path.past_subanswers), 1):
        print(f"  Step {i}: {sq}")
        print(f"    -> {sa[:150]}...\n")

    print(f"Final Answer:\n{answer}")

    await rag.finalize_storages()


if __name__ == "__main__":
    asyncio.run(main())
