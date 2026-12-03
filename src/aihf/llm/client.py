"""The connection to our vLLM server (OpenAI-compatible API).

Agents never build a model themselves: they receive the object made by `make_chat_model` and
call `.invoke()`, `.bind_tools()` or `.with_structured_output()` on it.
"""

from typing import Any

from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI

from aihf.llm.think import split_think


class AihfChatOpenAI(ChatOpenAI):
    """LangChain's ChatOpenAI, plus one change: a reply's thinking is kept apart from its answer.

    The answer stays in `.content`; the thinking goes to `.additional_kwargs["reasoning"]`, where
    the call log picks it up. Thinking arrives in one of two ways:
      - in its own field of the reply (`reasoning`, or `reasoning_content` in older vLLM), when the
        server runs a reasoning parser (Qwen3.8: `--reasoning-parser qwen3`). LangChain drops
        that field, so we read it from the raw reply ourselves;
      - inline as <think>...</think> in the text, when no parser runs: we cut it out.
    (Upstream subclasses ChatOpenAI in the same way, see `llm_clients/openai_client.py`.)
    """

    def _create_chat_result(self, response: Any, generation_info: dict | None = None) -> ChatResult:
        # Called for every reply from the server: plain, tool-calling and structured calls.
        result = super()._create_chat_result(response, generation_info)
        cleaned = []
        for i, gen in enumerate(result.generations):
            message = gen.message
            reasoning = _reasoning_field(response, i)
            if isinstance(message.content, str) and "think>" in message.content:
                answer, inline = split_think(message.content)
                message.content = answer
                reasoning = "\n".join(part for part in (reasoning, inline) if part)
            if reasoning:
                message.additional_kwargs["reasoning"] = reasoning
            cleaned.append(ChatGeneration(message=message, generation_info=gen.generation_info))
        return ChatResult(generations=cleaned, llm_output=result.llm_output)


def make_chat_model(
    base_url: str,
    model: str,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    reasoning_effort: str | None = None,
    extra_body: dict | None = None,
    timeout: float = 600,
    max_retries: int = 2,
    callbacks: list | None = None,
    http_client: Any = None,
) -> AihfChatOpenAI:
    """Build the model object the agents talk to.

    base_url          e.g. "http://localhost:28152/v1" (the job sets the port)
    model             the --served-model-name, e.g. "llama-3.1-8b"
    temperature       None = send nothing, so vLLM uses the model's own defaults from
                      generation_config.json (CLAUDE.md §3.5). 0 for the reference run.
    reasoning_effort  only for gpt-oss ("low" = quick, "high" = deep); sent in the request body
    extra_body        more request settings, merged into every request, e.g. a model mode from
                      its yaml: {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20}
    callbacks         e.g. [JsonlCallLog(path)]: called on every model call
    http_client       only for tests (a fake server); leave None
    """
    return AihfChatOpenAI(
        base_url=base_url,
        api_key="EMPTY",  # our own server: no key needed
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        extra_body=_body(extra_body, reasoning_effort),
        timeout=timeout,
        max_retries=max_retries,
        callbacks=callbacks,
        http_client=http_client,
    )


def _reasoning_field(response: Any, i: int) -> str:
    """The thinking in reply choice i's own field ("" if none). The reply is the openai SDK's
    object, or a plain dict; vLLM names the field `reasoning` (`reasoning_content` before)."""
    if isinstance(response, dict):
        choices = response.get("choices") or []
        message = (choices[i].get("message") or {}) if i < len(choices) else {}
        return message.get("reasoning") or message.get("reasoning_content") or ""
    choices = getattr(response, "choices", None) or []
    if i >= len(choices):
        return ""
    message = choices[i].message
    return getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None) or ""


def _body(extra_body: dict | None, reasoning_effort: str | None) -> dict | None:
    """The extra request body: `extra_body` plus reasoning_effort if given; None if empty."""
    body = dict(extra_body or {})
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    return body or None
