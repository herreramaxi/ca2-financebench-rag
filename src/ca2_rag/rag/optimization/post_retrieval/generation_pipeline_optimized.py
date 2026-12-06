from dataclasses import dataclass
from langchain.chat_models import BaseChatModel
from ca2_rag.rag.generation.generation_pipeline_base import GenerationPipelineBase
from ca2_rag.rag.retrieval.retriever_base import RetrieverBase
from ca2_rag.timed import timed
from ca2_rag.tracing import traced

@dataclass
class GenerationPipelineOptimized(GenerationPipelineBase):
    retriever: RetrieverBase
    model: BaseChatModel
    citation_enabled:bool = False
    
    @traced("chain")
    @timed
    def invoke(self, query, k=10, model: BaseChatModel|None = None):    
      model = model if model else self.model
      retrieved_docs = self.retriever.retrieve_documents(query = query, k=k)
      retrieved_context= str.join("\n",[ f"""CHUNK #{index}
                                        {doc.metadata['prefix']}
                                        {doc.metadata['original_content']}"""
                                        for index, doc in enumerate(retrieved_docs)])
      

      augmented_prompt = f"""You have been tasked with helping us to answer the following question:
<QUESTION>
{query}
</QUESTION>

You have access to the following documents which are meant to provide context as you answer the question:
<DOCUMENTS>
{retrieved_context}
</DOCUMENTS>

**Answering rules:**
- Use only the documents above. Do not use outside knowledge.
- If the documents do not contain the answer, say that you don't know.
- Give the figure exactly as stated, including units.
- If the answer is a number, just answer that number (with its corresponding unit) and do not add anything else.
- Answer directly, with no preamble."""

      if self.citation_enabled:
        augmented_prompt += """\n**Citation rules:**
      - Put the document id in square brackets immediately after each claim, for example [1].
      - If several documents support the same claim, cite each one, for example [1][2].
      - Cite a document only if the claim appears in that document.
      - If you do not know, cite nothing.
      - After the answer, list only the documents you cited, one per line, copying the header values unchanged:
        [1] source: <source>, page: <page>"""

      response = model.invoke(augmented_prompt)
      return response, retrieved_docs