# agents/bedrock_llm.py
"""
The only module that talks to Bedrock. Every call goes through the same steps:
cache lookup -> reserve budget -> call -> settle real cost -> record usage.
"""
import hashlib
import json
import logging
import os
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
from runtime.context import LLMCall, current
from runtime.pricing import cost_usd, normalize_model_id
from runtime.spend import SpendLedger

settings.load()
logger = logging.getLogger(__name__)

# Haiku 5.5 is listed at a tenth of the Haiku 4.5 price. global. avoids the 10% regional premium.
DEFAULT_MODEL = "global.anthropic.claude-haiku-5-5"
MODEL_FAST = os.getenv("MODEL_FAST", DEFAULT_MODEL)
MODEL_STRONG = os.getenv("MODEL_STRONG", DEFAULT_MODEL)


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
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, response TEXT)")
        self._lock = threading.Lock()

    @staticmethod
    def key(request: Dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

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
    def __init__(self, model_id: str, client: Any = None):
        self.model_id = model_id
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

    def converse(self, turns: list, system_prompt: str = None, tools: list = None, max_tokens: int = 2048) -> Reply:
        """One Converse turn. `turns` and `tools` use Bedrock's own message format."""
        settings = _family_settings(self.model_id)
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
        key = ReplyCache.key(request) if self._cache else ""
        if self._cache and (hit := self._cache.get(key)):
            usage = hit.get("usage", {})
            run.record(LLMCall(self.model_id, usage.get("inputTokens", 0), usage.get("outputTokens", 0),
                               0.0, hit.get("stopReason", ""), cost_usd=0.0, cached=True))
            return hit

        def send() -> tuple:
            response = self.client.converse(**request)
            usage = response.get("usage") or {}
            return response, int(usage.get("inputTokens", 0)), int(usage.get("outputTokens", 0))

        response = _metered(self.model_id, _estimate_input_tokens(request), max_tokens, send,
                            billed=not self._injected)
        if response.get("stopReason") == "max_tokens":
            logger.warning("Response from %s truncated at max_tokens=%s", self.model_id, max_tokens)
        if self._cache:
            self._cache.put(key, response)
        return response


def _metered(model_id: str, input_tokens: int, output_tokens: int, send: Callable[[], tuple], billed: bool) -> Any:
    """
    Reserve the worst case, send, then settle the real cost. `send` returns (response, tokens in,
    tokens out). Every Bedrock request in the project goes through here.
    """
    run = current()
    worst_case = cost_usd(model_id, input_tokens, output_tokens)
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
                response, tokens_in, tokens_out = send()
                span.attributes.update({"gen_ai.usage.input_tokens": tokens_in, "gen_ai.usage.output_tokens": tokens_out})
        except (ClientError, BotoCoreError) as exc:
            if isinstance(exc, (ReadTimeoutError, ConnectionClosedError)):
                actual = worst_case  # AWS may have done the work and billed it
            raise ModelUnavailable(_explain(exc)) from exc
        actual = cost_usd(model_id, tokens_in, tokens_out) or 0.0
        stop_reason = response.get("stopReason", "") if isinstance(response, dict) else ""
        run.record(LLMCall(model_id, tokens_in, tokens_out, round((time.perf_counter() - start) * 1000, 1),
                           stop_reason, cost_usd=actual))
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
            return answer, int(answer.get("inputTextTokenCount", 0)), 0

        return _metered(self.model_id, len(text) // 2 + 10, 0, send, billed=not self._injected)["embedding"]


def _explain(exc: Exception) -> str:
    """A short reason with a next step. Never includes request headers or credentials."""
    code = exc.response["Error"].get("Code", "") if isinstance(exc, ClientError) else type(exc).__name__
    hints = {
        "AccessDeniedException": "the IAM user needs bedrock:InvokeModel, and the model must be enabled in this Region",
        "UnrecognizedClientException": "the access key or secret in .env is not valid",
        "InvalidSignatureException": "the secret access key in .env does not match the key id",
        "ExpiredTokenException": "the temporary credentials have expired",
        "NoCredentialsError": "add AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY to .env",
        "ThrottlingException": "too many requests; wait or lower the concurrency",
        "403": "the network refused the connection to Bedrock, before AWS saw it",
    }
    detail = "" if code in hints else f" {str(exc)[:300]}"
    return f"Bedrock call failed ({code or 'unknown'}): {hints.get(code, '')}{detail}".strip()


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
