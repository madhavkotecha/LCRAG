"""Example: CoRAG + LightRAG with OpenAI.

Demonstrates the full pipeline:
1. Initialize LightRAG (builds knowledge graph from documents)
2. Insert documents (entity/relation extraction happens automatically)
3. Run CoRAG iterative retrieval over the knowledge graph
"""

import os
import asyncio
from lightrag import LightRAG
from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed
from lightrag.utils import setup_logger

from corag_lightrag import CoRagLightRAGAgent, CoRAGLightRAGConfig

setup_logger("lightrag", level="INFO")
setup_logger("corag_lightrag", level="INFO")

WORKING_DIR = "./rag_storage"
os.makedirs(WORKING_DIR, exist_ok=True)


async def main():
    # 1. Initialize LightRAG with knowledge graph
    rag = LightRAG(
        working_dir=WORKING_DIR,
        embedding_func=openai_embed,
        llm_model_func=gpt_4o_mini_complete,
    )
    await rag.initialize_storages()

    # 2. Insert documents — LightRAG extracts entities & relations automatically
    sample_text = """
    Quantum computing leverages quantum mechanical phenomena such as superposition
    and entanglement to perform computations. Unlike classical bits, quantum bits
    (qubits) can exist in multiple states simultaneously.

    Google's Sycamore processor achieved quantum supremacy in 2019 by performing
    a calculation in 200 seconds that would take a classical supercomputer
    approximately 10,000 years. IBM has been developing its own quantum processors,
    with the Eagle processor featuring 127 qubits released in 2021.

    Quantum error correction remains one of the biggest challenges. Surface codes
    are the leading approach, requiring thousands of physical qubits per logical
    qubit. Companies like IonQ use trapped-ion technology, while Rigetti and
    Google use superconducting circuits.

    Applications include drug discovery through molecular simulation, optimization
    problems in logistics, cryptography (Shor's algorithm threatens RSA encryption),
    and machine learning acceleration.
    """
    await rag.ainsert(sample_text)
    print("Documents indexed into LightRAG knowledge graph.\n")

    # 3. Create CoRAG agent with LightRAG backend
    agent = CoRagLightRAGAgent(
        rag=rag,
        llm_func=gpt_4o_mini_complete,
        config=CoRAGLightRAGConfig(
            max_path_length=3,
            decode_strategy="greedy",
            retrieval_mode="hybrid",
            top_k=20,
            task_desc="answer complex questions about quantum computing using a knowledge graph",
        ),
    )

    # 4. Ask a complex multi-hop question
    question = (
        "How do the quantum computing approaches of Google and IBM differ, "
        "and what are the implications for quantum error correction?"
    )
    print(f"Question: {question}\n")

    answer, path = await agent.aquery(question)

    print(f"Retrieval chain ({len(path.past_subqueries)} steps):")
    for i, (sq, sa) in enumerate(zip(path.past_subqueries, path.past_subanswers), 1):
        print(f"  Step {i}: {sq}")
        print(f"    -> {sa[:150]}...")
        print()

    print(f"Final Answer:\n{answer}")

    # 5. Try best-of-N for higher quality
    print("\n--- Best-of-4 ---\n")
    answer2, path2 = await agent.aquery(
        "What are the most promising near-term applications of quantum computing and why?",
        config=CoRAGLightRAGConfig(
            decode_strategy="best_of_n",
            best_n=4,
            max_path_length=3,
            retrieval_mode="mix",
        ),
    )
    print(f"Answer:\n{answer2}")

    await rag.finalize_storages()


if __name__ == "__main__":
    asyncio.run(main())
