"""Our own client (aihf.llm) against a running vLLM server: chat, tool call, form, call log.

Runs inside a GPU job, next to test_vllm_smoke.py (same environment variables, see there).
The call log is written to logs/llm_check-<job id>.jsonl so it can be opened after the job.

A model with a `think` mode (Qwen3.8) gets three more checks, as our judges use it: the thinking
stays out of the answer, a form still comes out right after thinking, and the thinking reaches
the call log (logs/llm_check_think-<job id>.jsonl). They print the token counts, to size the
judges' answer cap. Models without that mode (Llama) skip them.
"""

import json
import os
from pathlib import Path
from typing import Literal

import pytest
import yaml
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from aihf.llm import JsonlCallLog, invoke_structured, make_chat_model

pytestmark = pytest.mark.gpu

REPO = Path(__file__).resolve().parents[2]
LOG = REPO / "logs" / f"llm_check-{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
THINK_LOG = REPO / "logs" / f"llm_check_think-{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        pytest.fail(f"{name} is not set; run these tests through slurm/smoke_dev.sbatch")
    return value


@pytest.fixture(scope="module")
def cfg() -> dict:
    return yaml.safe_load((REPO / _env("AIHF_MODEL_CONFIG")).read_text())


@pytest.fixture(scope="module")
def llm(cfg):
    LOG.unlink(missing_ok=True)
    # temperature 0 so the answers are as repeatable as possible for a test; a model with modes
    # answers in its no_think mode (the quick roles' mode)
    mode = (cfg.get("modes") or {}).get("no_think") or {}
    body = {k: v for k, v in mode.items() if k != "temperature"}
    return make_chat_model(_env("AIHF_VLLM_URL").rstrip("/"), cfg["name"], temperature=0,
                           max_tokens=256, timeout=120, max_retries=0, extra_body=body or None,
                           callbacks=[JsonlCallLog(LOG)])


@pytest.fixture(scope="module")
def llm_think(cfg):
    """The judges' set-up: the think mode with its own sampling, a 16,384-token cap."""
    mode = (cfg.get("modes") or {}).get("think")
    if not mode:
        pytest.skip(f"{cfg['name']} has no think mode")
    THINK_LOG.unlink(missing_ok=True)
    return make_chat_model(_env("AIHF_VLLM_URL").rstrip("/"), cfg["name"], max_tokens=16384,
                           timeout=900, max_retries=0, extra_body=mode,
                           callbacks=[JsonlCallLog(THINK_LOG)])


@tool
def get_stock_price(ticker: str) -> float:
    """Get the latest closing price for a stock ticker, e.g. AAPL."""
    return 123.45


class Decision(BaseModel):
    """A trading decision, the same kind of form our Portfolio Manager fills in."""

    rating: Literal["Buy", "Overweight", "Hold", "Underweight", "Sell"]
    reason: str = Field(description="One sentence explaining the rating")


def test_chat(llm):
    reply = llm.invoke([SystemMessage("Answer with just the number."), HumanMessage("2 + 2?")])
    assert "4" in reply.content


def test_tool_call(llm):
    reply = llm.bind_tools([get_stock_price], tool_choice="auto").invoke(
        "What is the latest closing price of AAPL? Use the tool.")
    assert reply.tool_calls, f"no tool call; the model answered: {reply.content!r}"
    assert reply.tool_calls[0]["name"] == "get_stock_price"


def test_form(llm):
    form, text = invoke_structured(
        llm, Decision,
        "A company just beat earnings expectations by 20% and raised guidance. "
        "Give a trading rating and a one-sentence reason.",
        agent="check")
    print(f"form: {form!r}")
    assert form is not None, f"form failed, plain-text fallback: {text!r}"


def test_call_log_has_every_call_with_real_token_counts(llm):
    lines = [json.loads(line) for line in LOG.read_text().splitlines()]
    print(f"call log: {LOG} ({len(lines)} lines)")
    assert len(lines) == 3  # chat, tool call, form (no fallback)
    for line in lines:
        assert line["error"] is None
        assert line["input_tokens"] > 0 and line["output_tokens"] > 0
        assert line["latency_ms"] > 0
    assert lines[1]["tools"] == ["get_stock_price"]


def test_think_answer_is_clean_and_thinking_is_kept(llm_think):
    reply = llm_think.invoke([SystemMessage("Answer with just the number."), HumanMessage("17 * 3?")])
    reasoning = reply.additional_kwargs.get("reasoning", "")
    print(f"answer: {reply.content!r}; thinking: {len(reasoning)} chars; "
          f"output tokens: {reply.usage_metadata['output_tokens']}")
    assert "51" in reply.content
    assert "<think>" not in reply.content and "</think>" not in reply.content
    assert reasoning, "no thinking came back: is --reasoning-parser set?"


def test_think_then_form(llm_think):
    # What the Research Manager and Portfolio Manager do: think, then fill the form.
    form, text = invoke_structured(
        llm_think, Decision,
        "A company just beat earnings expectations by 20% and raised guidance, but its stock "
        "already trades at 45 times earnings. Give a trading rating and a one-sentence reason.",
        agent="check")
    print(f"form after thinking: {form!r}")
    assert form is not None, f"form failed after thinking, plain-text fallback: {text!r}"


def test_think_log_has_the_thinking_and_token_counts(llm_think):
    lines = [json.loads(line) for line in THINK_LOG.read_text().splitlines()]
    print(f"think call log: {THINK_LOG}")
    for line in lines:
        print(f"  output tokens {line['output_tokens']}, thinking {len(line['reasoning'])} chars, "
              f"{line['latency_ms'] / 1000:.1f} s, params {line['params']}")
    assert len(lines) == 2  # the chat and the form, no fallback
    for line in lines:
        assert line["error"] is None
        assert line["reasoning"], "the thinking is missing from the call log"
        assert line["params"]["chat_template_kwargs"] == {"enable_thinking": True}
