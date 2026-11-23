from dataclasses import dataclass
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from ca2_rag.rag.retrieval.retriever_decorator import RetrieverDecorator

#TODO: Review
@dataclass
class RetrieverFusionFAISS(RetrieverDecorator):
    bm25_retriever: BM25Retriever
    # How many hits to take from each retriever before fusion.
    candidate_k: int = 50
    # Rank constant from Cormack, Clarke and Buettcher (2009).
    rrf_k: int = 60

    def retrieve_documents(self, query: str, k: int = 5) -> list[Document]:
        print("RetrieverFusionFAISS: retrieve_documents")
        documents, _ = self.retrieve_documents_with_scores(query, k)
        return documents

    def retrieve_documents_with_scores(self, query: str, k: int = 5) -> tuple[list[Document], list[float]]:
        pool = max(k, self.candidate_k)
        dense_results = self.decorated_retriever.retrieve_documents(query, pool)
        sparse_results = self._bm25_search(query, pool)
        return self._reciprocal_rank_fusion([dense_results, sparse_results], k)

    def _bm25_search(self, query: str, k: int) -> list[Document]:
        # BM25Retriever.invoke uses its own k, which defaults to 4.
        retriever = self.bm25_retriever
        n = min(k, len(retriever.docs))
        processed_query = retriever.preprocess_func(query)
        return list(retriever.vectorizer.get_top_n(processed_query, retriever.docs, n=n))

    def _document_key(self, doc: Document) -> str:
        return doc.page_content

    def _reciprocal_rank_fusion(
        self, rankings: list[list[Document]], k: int
    ) -> tuple[list[Document], list[float]]:
        scores: dict[str, float] = {}
        chosen: dict[str, Document] = {}
        for ranking in rankings:
            seen_in_ranking: set[str] = set()
            for rank, doc in enumerate(ranking, start=1):
                key = self._document_key(doc)
                if key in seen_in_ranking:
                    continue
                seen_in_ranking.add(key)
                scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank)
                chosen.setdefault(key, doc)

        ordered = sorted(scores, key=lambda key: scores[key], reverse=True)[:k]
        return [chosen[key] for key in ordered], [scores[key] for key in ordered]
