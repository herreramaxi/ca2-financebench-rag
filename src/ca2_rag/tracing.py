from collections.abc import Callable
from typing import Any

from langsmith import traceable


def traced(run_type: str = "chain") -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Open a LangSmith child run for a plain method.

    LangChain runnables already do this on ``.invoke()``. The retrievers and
    generation pipelines call ordinary methods, so they stay invisible unless
    the method itself is traced. The span is named after the class and attaches
    to whatever run is already active, including the ``search_in_rag`` tool.
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        owner, _, _method = func.__qualname__.rpartition(".")
        return traceable(name=owner or func.__name__, run_type=run_type)(func)

    return decorator
