from dataclasses import dataclass, field
from typing import Any
from gradio.server_messages import BaseMessage
from langchain.agents import create_agent
from langchain.chat_models import BaseChatModel
from langchain.messages import HumanMessage
from langchain.tools import ToolRuntime
from langchain_community.tools import tool

from ca2_rag.rag.generation.generation_pipeline_base import GenerationPipelineBase

@dataclass
class AgentContext:
    rag: GenerationPipelineBase 

@dataclass
class RagAgent:
    model:BaseChatModel
    rag: GenerationPipelineBase 
    use_query_expansion: bool = False
    welcome_message: str = (
        "Hello! I'm **LADON**, your financial filings assistant. "
        "Ask me questions about company SEC filings (such as 10-K and 10-Q statements, "
        "line items, or financial ratios), and I'll answer strictly from the indexed documents."
    )
    _agent: Any | None = None 
    _message_history: list[BaseMessage] = field(default_factory=list)
    def __post_init__(self):
        self._agent = create_agent(model = self.model,
                              tools=[search_in_rag],
                              system_prompt=self._get_system_prompt()  ,
                              context_schema = AgentContext                      
                              )
    
    def _get_system_prompt(self):
        prompt = """You answer questions about company filings.

    Call search_in_rag before any factual answer. Do not answer from memory.

    The tool returns:
    - response: a draft answer written only from retrieved filing chunks
    - retrieved_documents: those chunks, each with content and metadata

    How to answer:
    - Treat retrieved_documents as the only evidence.
    - Keep the draft when the chunks support it. Correct it when they do not.
    - If the chunks do not contain the answer, say you don't know.
    - Do not add facts, figures, or sources that are not in the chunks.
    - Give figures exactly as stated, including units.
    - If a citation is provided by the RAG response, then the citation block must be copied unchanged.
    - If the RAG answer says it doesn't know, or the chunks look incomplete, call the tool again with a larger k, following the tool description. Stop if a second search still does not contain the answer.
    - Format output in clean Markdown. Write formulas and calculations as plain readable arithmetic (for example, `365 * ((25,309 + 34,616) / 2) / (111,934 + (16,047 - 11,461)) = 93.86 days`) 
      never use LaTeX math notation (`\\[...\\]`, `\\(...\\)`, `$$...$$`, `\\frac`, `\\times`).
    - Answer directly, with no preamble."""
    
        if self.use_query_expansion:
            prompt+="""- Use Query expansion procedure by calling multiple times (ONLY 3 Maximum) the tool search_in_rag. At the end, consolidate the information retrieved and synthesis an answer.
            
            Query Expansion:
            - Implement a query expansion, where the original query is enriched to retrieve more relevant information.
            - The technique you must use is multi-query expansion, where multiple variations (ONLY 3) of the original query are generated.
            - You must provide the original query as it is and provide 3 variations.
            Example: 
            Original Query: How does the climate change affect polar bears?
            Multi-query expansion will generate the following:
            # query 1 (Original):  How does the climate change affect polar bears?
            # query 2: Impact of global warning on polar bears
            ...
            # query 4: Impact of global warning on polar bearsWHat are the consequencies of climate change for polar bear habitats?            
            """
            
        return prompt
    
    
    def invoke(self, query):
        context = AgentContext(self.rag)
        human_msg = HumanMessage(query)
        self._message_history.append(human_msg)
        
        response = self._agent.invoke({ 'messages': self._message_history}, context= context)
        ai_response = response["messages"][-1]
        self._message_history.append(ai_response)
        
        return ai_response
        
@tool
def search_in_rag(query:str,  runtime: ToolRuntime[AgentContext], k:int = 20):
    """Request an internal RAG service to provide a grounded answer to user query.

    Args:
    query (str): The user query.
    k (int): How many chunks to retrieve from RAG. Start with 20, if you can't find the required information use 40, after that increase by 10. 
    """
    response, docs = runtime.context.rag.invoke(query, k)
    
    return {
        "response": response,
        "retrieved_documents": [
            {
                "content": doc.page_content, 
                "metadata": doc.metadata
            }  for doc in docs
        ]
    }
    
