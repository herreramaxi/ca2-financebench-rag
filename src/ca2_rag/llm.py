from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_deepseek import ChatDeepSeek
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv(override=True)


def get_embeddings(
    model: str = "text-embedding-3-large", *, show_progress_bar: bool = False
) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=model, show_progress_bar=show_progress_bar, max_retries=5)


def _openai(model: str, **kwargs) -> ChatOpenAI:
    return ChatOpenAI(model=model, max_retries=3, timeout=60, **kwargs)


def _groq(model: str, **kwargs) -> ChatGroq:
    return ChatGroq(model=model, temperature=0, **kwargs)


def _deepseek(model: str, **kwargs) -> ChatDeepSeek:
    return ChatDeepSeek(model=model, temperature=0, max_retries=3, timeout=60, **kwargs)


models: dict[str, BaseChatModel] = {
    "openai/gpt-oss-20b": _groq("openai/gpt-oss-20b"),
    "openai/gpt-oss-20b-low": _groq("openai/gpt-oss-20b", reasoning_effort="low"),
    "openai/gpt-oss-20b-high": _groq("openai/gpt-oss-20b", reasoning_effort="high"),
    "openai/gpt-oss-120b": _groq("openai/gpt-oss-120b"),
    "openai/gpt-oss-120b-high": _groq(
        "openai/gpt-oss-120b", reasoning_effort="high", max_retries=3
    ),
    "qwen/qwen3.8-27b": _groq("qwen/qwen3.8-27b"),
    "gpt-5-nano": _openai("gpt-5-nano", reasoning_effort="low"),
    "gpt-5.5": _openai("gpt-5.5", reasoning_effort="low"),
    "gpt-6-luna": _openai("gpt-6-luna", reasoning_effort="medium"),
    "gpt-6-luna-none": _openai("gpt-6-luna", reasoning_effort="none"),
    "gpt-6-luna-low": _openai("gpt-6-luna", reasoning_effort="low"),
    "gpt-6-luna-medium": _openai("gpt-6-luna",reasoning_effort="medium"),
    "gpt-6.2-sol": _openai("gpt-6.2-sol"),
    "gpt-6.2-sol-medium": _openai("gpt-6.2-sol", reasoning_effort="medium"),
    "gpt-6.2-astra": _openai("gpt-6.2-astra", reasoning_effort="medium"),
    "gpt-6.2-astra-medium": _openai("gpt-6.2-astra", reasoning_effort="medium"),
    "gpt-6.2-astra-max": _openai("gpt-6.2-astra", reasoning_effort="max"),
    "gpt-6-astra": _openai("gpt-6-astra", reasoning_effort="low"),
    "deepseek-flash-low": _deepseek("deepseek-flash",reasoning_effort="low"),
    "deepseek-flash-medium": _deepseek("deepseek-flash",reasoning_effort="medium"),
    "deepseek-flash-high": _deepseek("deepseek-flash",reasoning_effort="high"),
    "deepseek-flash-none": _deepseek("deepseek-flash",extra_body={"thinking": {"type": "disabled"}}),
    # https://github.com/deepseek-ai/DeepSeek-V3/issues/1376
    "deepseek-v4-pro": _deepseek(
        "deepseek-v4-pro",
        extra_body={"thinking": {"type": "disabled"}},
    ),
}


def get_llm(model_name: str, **kwargs) -> BaseChatModel:
    """Return the registered model, or a copy with kwargs applied."""
    model = models[model_name]
    if not kwargs:
        return model
    return model.model_copy(update=kwargs)
