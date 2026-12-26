# agents/bedrock_llm.py
"""
The only module that talks to Bedrock. Every call goes through the same steps:
cache lookup -> reserve budget -> call -> settle real cost -> record usage.
"""
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, ConnectionClosedError, ReadTimeoutError

from eval.tracer import tracer
from runtime import settings
from runtime.context import LLMCall, Paused, current
from runtime.pricing import cost_usd, normalize_model_id
from runtime.spend import SpendLedger

settings.load()
logger = logging.getLogger(__name__)

# Haiku 5.5 is listed at a tenth of this price, but many AWS accounts cannot use it yet. If
# `python cli.py check` says yours can, set MODEL_FAST. global. avoids the 10% regional premium.
DEFAULT_MODEL = "global.anthropic.claude-haiku-4-5-20251001-v1:0"
MODEL_FAST = os.getenv("MODEL_FAST", DEFAULT_MODEL)
MODEL_STRONG = os.getenv("MODEL_STRONG", DEFAULT_MODEL)


THINKING_ROOM = 10_000


class ModelUnavailable(RuntimeError):
    """Infrastructure failure: throttling, timeout, network or access. Not a wrong answer."""


class ModelResponseError(RuntimeError):
    """The model answered but gave no usable text, e.g. it was cut off before writing any."""


@dataclass(frozen=True)
class Reply:
    """A model turn: text, plus any tools it wants to call."""
    text: str
    tool_calls: List[Dict[str, Any]]
    message: Dict[str, Any]
    stop_reason: str


def _family_settings(model_id: str) -> Dict[str, Any]:
    """Request differences between model generations."""
    name = normalize_model_id(model_id)
    if "claude-haiku-5" in name:
        # Rejects temperature. Thinks by default, and thinking counts towards max_tokens, so short
        # calls would return nothing. Turn it off; the graph supplies the reasoning steps.
        return {"extra": {"thinking": {"type": "disabled"}}}
    if "-5" in name.replace("-4-5", "").replace("-3-5", ""):
        return {}  # other 5.x models: no temperature, adaptive thinking stays on
    return {"temperature": 0.2}


class ReplyCache:
    """Optional exact-match cache (LLM_CACHE=path). Lets an interrupted eval resume for free."""

    def __init__(self, path: str):
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
        self._db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, response TEXT)")
        self._lock = threading.Lock()

    @staticmethod
    def key(request: Dict[str, Any], resume_key: str = "") -> str:
        return hashlib.sha256((resume_key + json.dumps(request, sort_keys=True)).encode()).hexdigest()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._db.execute("SELECT response FROM replies WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, response: Dict[str, Any]) -> None:
        kept = {k: response[k] for k in ("output", "usage", "stopReason") if k in response}
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO replies VALUES (?, ?)", (key, json.dumps(kept)))


def _estimate_input_tokens(request: Dict[str, Any]) -> int:
    """Deliberately high: English averages about four characters a token, and this assumes two."""
    return len(json.dumps(request, ensure_ascii=False).encode()) // 2 + 500


def _bedrock_client() -> Any:
    return boto3.client(
        "bedrock-runtime",
        region_name=os.getenv("AWS_REGION", "us-east-1"),
        config=Config(retries={"max_attempts": 5, "mode": "adaptive"}, read_timeout=120),
    )


class BedrockLLM:
    def __init__(self, model_id: str, client: Any = None, pause_at: float = float("inf"), thinking: bool = False):
        """
        `thinking` lets the model reason before it answers (Claude 4.6 decides how much is needed).
        After `pause_at` (a time.time() value) no new request is sent; `Paused` is raised instead.
        """
        self.model_id = model_id
        self.thinking = thinking
        self.pause_at = pause_at
        self._client = client
        self._injected = client is not None  # a test double: nothing is billed
        self._cache = ReplyCache(os.environ["LLM_CACHE"]) if os.getenv("LLM_CACHE") else None

    @property
    def client(self):
        # Created on first use, so importing the project needs neither keys nor a network.
        # boto3 reads AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY or AWS_BEARER_TOKEN_BEDROCK itself.
        if self._client is None:
            self._client = _bedrock_client()
        return self._client

    def invoke(self, messages: list, system_prompt: str = None, max_tokens: int = 2048) -> str:
        """Plain text in, plain text out."""
        turns = [{"role": m["role"], "content": [{"text": m["content"]}]} for m in messages]
        reply = self.converse(turns, system_prompt=system_prompt, max_tokens=max_tokens)
        if not reply.text:
            raise ModelResponseError(f"{self.model_id} returned no text (stop reason: {reply.stop_reason})")
        return reply.text

    def converse(self, turns: list, system_prompt: str = None, tools: list = None, max_tokens: int = 2048,
                 cache_prompt: bool = False) -> Reply:
        """
        One Converse turn. `turns` and `tools` use Bedrock's own message format. `cache_prompt` is for
        long conversations: everything up to the last turn is then re-read cheaply on the next call.
        """
        settings = _family_settings(self.model_id)
        if self.thinking:  # thinking rejects a temperature, and its tokens count towards the maximum
            settings = {"extra": {"thinking": {"type": "adaptive"}}}
            max_tokens = max_tokens + THINKING_ROOM
        request: Dict[str, Any] = {
            "modelId": self.model_id, "messages": turns, "inferenceConfig": {"maxTokens": max_tokens},
        }
        if "temperature" in settings:
            request["inferenceConfig"]["temperature"] = settings["temperature"]
        if "extra" in settings:
            request["additionalModelRequestFields"] = settings["extra"]
        if system_prompt:
            request["system"] = [{"text": system_prompt}]
        if tools:
            request["toolConfig"] = {"tools": tools}
        if cache_prompt:
            request = _with_cache_points(request)

        response = self._send(request, max_tokens)
        message = response["output"]["message"]
        blocks = message.get("content") or []
        # Pick blocks by type. The first block can be reasoning, so content[0]["text"] is unsafe.
        return Reply(
            text="".join(b["text"] for b in blocks if "text" in b).strip(),
            tool_calls=[b["toolUse"] for b in blocks if "toolUse" in b],
            message=message,
            stop_reason=response.get("stopReason", ""),
        )

    def _send(self, request: Dict[str, Any], max_tokens: int) -> Dict[str, Any]:
        run = current()
        key = ReplyCache.key(request, run.resume_key) if self._cache else ""
        if self._cache and (hit := self._cache.get(key)):
            used = _usage(hit)
            first_cost = cost_usd(self.model_id, used.input_tokens, used.output_tokens, used.cache_read, used.cache_write) or 0.0
            if run.resume_key:  # a resumed run has already used this much of its own budget
                run.budget.settle(0.0, first_cost)
            run.record(LLMCall(self.model_id, used.input_tokens + used.cache_read + used.cache_write, used.output_tokens,
                               0.0, hit.get("stopReason", ""), cost_usd=0.0, cached=True, replayed_usd=first_cost))
            return hit
        if time.time() > self.pause_at:
            raise Paused("time limit reached before the next model call")

        def send() -> tuple:
            response = self.client.converse(**request)
            return response, _usage(response)

        response = _metered(self.model_id, _estimate_input_tokens(request), max_tokens, send,
                            billed=not self._injected)
        if response.get("stopReason") == "max_tokens":
            logger.warning("Response from %s truncated at max_tokens=%s", self.model_id, max_tokens)
        if self._cache:
            self._cache.put(key, response)
        return response


def _with_cache_points(request: Dict[str, Any]) -> Dict[str, Any]:
    """Mark the end of the fixed part (tools, system) and of the conversation so far."""
    point = {"cachePoint": {"type": "default"}}
    marked = dict(request)
    if "system" in request:
        marked["system"] = [*request["system"], point]
    if "toolConfig" in request:
        marked["toolConfig"] = {**request["toolConfig"], "tools": [*request["toolConfig"]["tools"], point]}
    last = request["messages"][-1]
    marked["messages"] = [*request["messages"][:-1], {**last, "content": [*last["content"], point]}]
    return marked


@dataclass(frozen=True)
class Usage:
    input_tokens: int       # the part of the prompt that was not cached
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0


def _usage(response: Dict[str, Any]) -> Usage:
    usage = response.get("usage") or {}
    return Usage(int(usage.get("inputTokens", 0)), int(usage.get("outputTokens", 0)),
                 int(usage.get("cacheReadInputTokens", 0)), int(usage.get("cacheWriteInputTokens", 0)))


def _metered(model_id: str, input_tokens: int, output_tokens: int, send: Callable[[], tuple], billed: bool) -> Any:
    """
    Reserve the worst case, send, then settle the real cost. `send` returns (response, Usage). Every
    Bedrock request in the project goes through here.
    """
    run = current()
    worst_case = cost_usd(model_id, 0, output_tokens, cache_write=input_tokens)  # storing a prompt costs the most
    if worst_case is None:
        raise ValueError(f"no price for {model_id}; add it to runtime/pricing.py so spending can be capped")
    run.budget.reserve(worst_case)
    ledger = project_ledger() if billed else None
    row, actual = None, 0.0
    try:
        if ledger:
            row = ledger.reserve(run.run_id, model_id, worst_case)
        start = time.perf_counter()
        try:
            with tracer.span(run.run_id, f"chat {model_id}", attributes={
                    "gen_ai.provider.name": "aws.bedrock", "gen_ai.request.model": model_id}) as span:
                response, used = send()
                tokens_in = used.input_tokens + used.cache_read + used.cache_write
                span.attributes.update({"gen_ai.usage.input_tokens": tokens_in,
                                        "gen_ai.usage.output_tokens": used.output_tokens,
                                        "gen_ai.usage.cache_read.input_tokens": used.cache_read})
        except (ClientError, BotoCoreError) as exc:
            if isinstance(exc, (ReadTimeoutError, ConnectionClosedError)):
                actual = worst_case  # AWS may have done the work and billed it
            raise ModelUnavailable(_explain(exc, model_id)) from exc
        actual = cost_usd(model_id, used.input_tokens, used.output_tokens, used.cache_read, used.cache_write) or 0.0
        stop_reason = response.get("stopReason", "") if isinstance(response, dict) else ""
        run.record(LLMCall(model_id, tokens_in, used.output_tokens, round((time.perf_counter() - start) * 1000, 1),
                           stop_reason, cost_usd=actual, prompt_cache_read=used.cache_read))
        return response
    finally:
        run.budget.settle(worst_case, actual)
        if row is not None:
            ledger.settle(row, actual)


class TitanEmbeddings:
    """Amazon Titan Text Embeddings V2 under the same spending limits as the chat models."""
    model_id = "amazon.titan-embed-text-v2:0"

    def __init__(self, client: Any = None, dimensions: int = 512):
        self._client, self._injected, self._dimensions = client, client is not None, dimensions

    def embed(self, text: str) -> List[float]:
        self._client = self._client or _bedrock_client()
        body = {"inputText": text[:40_000], "dimensions": self._dimensions, "normalize": True}

        def send() -> tuple:
            answer = json.loads(self._client.invoke_model(modelId=self.model_id, body=json.dumps(body))["body"].read())
            return answer, Usage(int(answer.get("inputTextTokenCount", 0)))

        return _metered(self.model_id, len(text) // 2 + 10, 0, send, billed=not self._injected)["embedding"]


def _explain(exc: Exception, model_id: str) -> str:
    """A short reason with a next step. Never includes request headers, credentials or the account id."""
    if not isinstance(exc, ClientError):
        code, message = type(exc).__name__, str(exc)
    else:
        code, message = exc.response["Error"].get("Code", "unknown"), exc.response["Error"].get("Message", "")
    if code == "AccessDeniedException":
        # AWS uses one code for two different problems, and they need different fixes.
        if "not available for this account" in message:
            hint = f"this AWS account cannot use {model_id}. Set MODEL_FAST in .env to a model it can use"
        elif "not authorized to perform" in message:
            hint = f"the IAM user has no permission for {model_id}. Allow bedrock:InvokeModel on it"
        else:
            hint = "check the IAM policy and that the model is enabled in this Region"
    else:
        hint = {
            "UnrecognizedClientException": "the access key or secret in .env is not valid",
            "InvalidSignatureException": "the secret access key in .env does not match the key id",
            "ExpiredTokenException": "the temporary credentials have expired",
            "NoCredentialsError": "add AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY to .env",
            "ThrottlingException": "too many requests; wait or lower the concurrency",
            "ResourceNotFoundException": f"{model_id} does not exist or has been retired",
            "403": "the network refused the connection to Bedrock, before AWS saw it",
        }.get(code, re.sub(r"\b\d{12}\b", "<account>", message)[:300])
    return f"Bedrock call failed ({code}): {hint}"


_ledger: Optional[SpendLedger] = None


def project_ledger() -> SpendLedger:
    """The lifetime ledger. Every call that uses a real client goes through it."""
    global _ledger
    if _ledger is None:
        _ledger = SpendLedger(os.getenv("BEDROCK_SPEND_DB", "bedrock_spend.db"))
    return _ledger


llm_fast = BedrockLLM(MODEL_FAST)
llm_strong = BedrockLLM(MODEL_STRONG)

# Names used by the existing agents.
llm = llm_haiku = llm_fast
llm_sonnet = llm_strong
