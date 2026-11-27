from attr import dataclass
from langsmith import BaseModel
from ca2_rag.timed import timed

@dataclass
class DocumentsSummarizer():
    model: BaseModel
    
    @timed
    def get_docs_summary(self, documents, top_pages:int = 20):    
        filtered= documents[:top_pages] if top_pages else documents
        #take the first 20 pages so llm calls go faster and we get a relevant summary of the doc wihtout wasting lot of tokens and time
        full_doc_content = "\n".join(d.page_content for d in filtered)
      
        # summary_prompt = f"Summarize the given document in a single paragraph\ndocument: {full_doc_content}"
        # summary_prompt = f"""Summarize this document in at most 50 words.
        #     The summary will be prepended to text chunks to improve retrieval relevance.
        #     Focus on the most important information and return only the summary.

        #     <document>
        #     {full_doc_content}
        #     </document>"""
        summary_prompt = f"""Describe the document in at most 50 words for contextual retrieval.
            Focus on what the document covers rather than summarizing specific results.
            Return only the summary.

            <document>
            {full_doc_content}
            </document>"""
        doc_summary = self.model.invoke(summary_prompt).text
        return doc_summary            