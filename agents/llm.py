"""Shared Ollama LLM utilities with JSON/Pydantic validation and retry."""
from __future__ import annotations

import json
import os
import re
from typing import TypeVar

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:latest")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")


class LLMError(Exception):
    """Raised when the local model cannot produce a valid structured output."""


def get_ollama(
    temperature: float = 0.0,
    num_ctx: int = 4096,
    format: str = "json",
) -> ChatOllama:
    """Return a configured ChatOllama instance using the project model."""
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        format=format,
        temperature=temperature,
        num_ctx=num_ctx,
    )


T = TypeVar("T", bound=BaseModel)


def _clean_json(text: str) -> str:
    """Strip markdown fences and surrounding whitespace from a model response."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _fallback_instance(schema: type[T], last_error: str) -> T:
    """Return a best-effort default instance when all retries have failed.

    The returned instance is valid for the caller to use without crashing, but
    string fields are annotated so downstream consumers can see that the model
    failed to produce proper JSON.
    """
    # Build with defaults where possible so required fields do not blow up.
    kwargs: dict = {}
    for name, field_info in schema.model_fields.items():
        if field_info.default is not None and field_info.default is not ...:
            kwargs[name] = field_info.default
        elif field_info.default_factory is not None:
            kwargs[name] = field_info.default_factory()
    instance = schema.model_construct(**kwargs)

    failure_note = f"llama3.2 JSON/parse failure: {last_error}"
    for name in schema.model_fields:
        current = getattr(instance, name, None)
        if current is None or current == "" or current == []:
            # Try to assign a safe sentinel that matches the field type.
            field_info = schema.model_fields[name]
            ann = field_info.annotation
            if ann is str or (isinstance(ann, type) and ann is str):
                setattr(instance, name, failure_note)
            elif ann in (bool, bool) or (isinstance(ann, type) and ann is bool):
                setattr(instance, name, False)
            elif ann in (int, float) or (isinstance(ann, type) and ann in (int, float)):
                setattr(instance, name, 0)
    return instance


def call_ollama_json(
    prompt: ChatPromptTemplate,
    input_vars: dict,
    schema: type[T],
    max_retries: int = 3,
    temperature: float = 0.0,
    num_ctx: int = 4096,
    raise_on_failure: bool = False,
) -> T:
    """Invoke the local Ollama model and parse the response into a Pydantic schema.

    Retries on JSON decode errors or validation failures. On the final failure it
    returns a fallback instance (with a failure note) rather than crashing, so the
    pipeline can continue and surface the limitation honestly.
    """
    llm = get_ollama(temperature=temperature, num_ctx=num_ctx)
    last_error = "unknown error"

    for attempt in range(max_retries):
        messages = prompt.format_messages(**input_vars)
        if attempt > 0:
            messages.append(
                SystemMessage(
                    content=(
                        f"Your previous response was invalid ({last_error}). "
                        "Return ONLY a single JSON object matching the requested schema. "
                        "No markdown, no explanations, no extra text."
                    )
                )
            )
        try:
            raw = llm.invoke(messages)
            text = raw.content if isinstance(raw.content, str) else str(raw.content)
            text = _clean_json(text)
            data = json.loads(text)
            return schema.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = f"{exc.__class__.__name__}: {exc}"[:300]

    if raise_on_failure:
        raise LLMError(f"Failed to get valid JSON from {OLLAMA_MODEL} after {max_retries} attempts: {last_error}")

    return _fallback_instance(schema, last_error)
