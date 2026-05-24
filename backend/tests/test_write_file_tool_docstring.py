from __future__ import annotations

import inspect

from deerflow.sandbox.tools import write_file_tool


def _underlying_callable():
    """Return the original Python function wrapped by the @tool decorator.

    LangChain's @tool decorator exposes the wrapped function via `.func`.
    Falling back to the object itself keeps this helper robust if the
    decorator implementation changes in a future LangChain version.
    """
    return getattr(write_file_tool, "func", write_file_tool)


def _docstring() -> str:
    return inspect.getdoc(_underlying_callable()) or ""


def test_write_file_docstring_contains_long_content_policy():
    doc = _docstring()

    assert "LONG-CONTENT POLICY" in doc, "Missing 'LONG-CONTENT POLICY' header — the LLM will not know it should chunk long reports and issue #3189 will regress."
    assert "3000 words" in doc, "Missing the 3000-word threshold that tells the LLM when chunking becomes mandatory."
    assert "2500 words" in doc, "Missing the 2500-word per-call cap that keeps each tool-call JSON payload below the streaming chunk-gap timeout."
    assert "append=True" in doc, "Missing the explicit `append=True` instruction for subsequent chunks; without it the LLM may overwrite earlier chunks."


def test_write_file_signature_is_backward_compatible():
    sig = inspect.signature(_underlying_callable())
    params = list(sig.parameters)

    assert params == ["runtime", "description", "path", "content", "append"], f"write_file_tool signature changed: {params!r}. This breaks backward compatibility with existing prompts and tool-call schemas. See issue #3189."
    assert sig.parameters["append"].default is False, "The `append` parameter must default to False so existing single-call usages (`write_file(path=..., content=...)`) keep creating fresh files rather than silently appending."
