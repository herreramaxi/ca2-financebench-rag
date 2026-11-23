from ca2_rag.rag.retrieval.retriever_base import RetrieverBase

def retrieve_and_adapt(retriever: RetrieverBase, query: str, k: int = 5):
    docs = retriever.retrieve_documents(query, k)
    retrieved = [
        {
            "rank": i + 1,
            "page_content": d.page_content,
            "metadata": dict(d.metadata),
        } for i, d in enumerate(docs)
    ]
    return retrieved