# CoRAG + LightRAG

Integrates [Microsoft's CoRAG](https://github.com/microsoft/LMOps/tree/main/corag) with [LightRAG](https://github.com/HKUDS/LightRAG) — replacing CoRAG's flat vector search with LightRAG's knowledge graph retrieval.

## The problem each solves

**CoRAG** answers complex multi-hop questions by iteratively decomposing them into sub-queries, retrieving at each step, and reformulating based on what it found so far. Its original retrieval backend is E5 embeddings over a Wikipedia corpus — flat vector search, no structure.

**LightRAG** builds a knowledge graph from your documents (entities, relationships, descriptions) and retrieves over it at two levels: local (specific entities and neighbors) and global (broad relationship patterns). Great structure, but single-shot retrieval.

## How they're integrated

CoRAG's retrieval loop stays intact. LightRAG replaces what it searches over.

```
Original CoRAG pipeline:
  Sub-query → E5 vector search → Wikipedia docs → LLM intermediate answer → next sub-query → ...

This integration:
  Sub-query → LightRAG graph retrieval → entities + relations + chunks → LLM intermediate answer → next sub-query → ...
```

Concretely, the original `search_by_http` call (which hits an E5 embedding server) is replaced with `LightRAG.aquery_data()`, which returns structured knowledge graph data — entity descriptions, relationship descriptions, and relevant text chunks. These get formatted as documents and fed into CoRAG's original intermediate answer prompt.

The `VllmClient` (vLLM-served Llama 3.1 8B) is replaced with any async LLM function compatible with LightRAG (OpenAI, Ollama, Gemini, etc.).

### What's preserved from CoRAG

- The three decoding strategies: `greedy`, `best_of_n`, `tree_search`
- The `sample_path` loop with duplicate sub-query detection and temperature bumping
- All three prompt templates verbatim (sub-query generation, intermediate answer, final answer)
- Tree search beam pruning with rollout-based state evaluation

### What changed

| CoRAG original | This integration |
|---|---|
| `E5Searcher` / `search_by_http` | `LightRAG.aquery_data()` |
| `VllmClient` (vLLM + Llama 3.1 8B) | Any async LLM function |
| Wikipedia corpus (KILT) | Your own documents |
| `RagPath.past_doc_ids` | `RagPath.past_retrieval_data` (KG entities, relations, chunks) |
| Logprob-based path scoring | LLM-based path scoring |

## Quick start

```bash
pip install lightrag-hku openai
```

```python
from lightrag import LightRAG
from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed
from corag_lightrag import CoRagLightRAGAgent, CoRAGLightRAGConfig

rag = LightRAG(working_dir="./storage", embedding_func=openai_embed, llm_model_func=gpt_4o_mini_complete)
await rag.initialize_storages()
await rag.ainsert("Your documents...")

agent = CoRagLightRAGAgent(rag=rag, llm_func=gpt_4o_mini_complete)
answer, path = await agent.aquery("Complex multi-hop question?")
```

See `example_openai.py` and `example_ollama.py` for full working examples.

## Citations

If you use this project, please cite both original papers:

```bibtex
@article{wang2025corag,
  title={Chain-of-Retrieval Augmented Generation},
  author={Wang, Liang and Chen, Haonan and Yang, Nan and Huang, Xiaolong and Dou, Zhicheng and Wei, Furu},
  journal={arXiv preprint arXiv:2501.14342},
  year={2025}
}

@inproceedings{guo2025lightrag,
  title={LightRAG: Simple and Fast Retrieval-Augmented Generation},
  author={Guo, Zirui and Xia, Lianghao and Yu, Yanhua and Ao, Tu and Huang, Chao},
  booktitle={Findings of the Association for Computational Linguistics: EMNLP 2025},
  pages={10746--10761},
  year={2025}
}
```

## Project structure

```
corag_lightrag/          # The integration layer
  agent.py               # CoRAG agent adapted for LightRAG (ported from LMOps/corag/src/agent/)
  config.py              # Configuration (mirrors LMOps/corag/src/config.py)
  prompts.py             # Prompt templates (verbatim from LMOps/corag/src/prompts.py)
LMOps/corag/             # Original CoRAG source (cloned)
LightRAG/                # Original LightRAG source (cloned)
```
