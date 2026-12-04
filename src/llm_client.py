from __future__ import annotations
from dataclasses import dataclass
import json
import logging
import re
import time
from typing import TYPE_CHECKING, Any, Callable

try:
    from openai import OpenAI, RateLimitError, APIStatusError
except ImportError:  # allows offline helpers & dry-run without openai installed
    OpenAI = None  # type: ignore
    RateLimitError = Exception  # type: ignore
    APIStatusError = Exception  # type: ignore

if TYPE_CHECKING:
    from openai import OpenAI as OpenAIClient
    from openai.types.chat import ChatCompletionMessageParam


@dataclass
class LLMResult:
    content: str
    reasoning: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class NemotronClient:
    """
    Lightweight wrapper for NVIDIA NIM Nemotron 3.5 Lightning 30B A3B.
    Handles:
      - enable_thinking toggle + reasoning_budget inside max_tokens
      - streaming with separate reasoning_content vs content callbacks
      - stripping leaked <think>...</think> blocks
      - RPM spacing + 429 exponential backoff
      - defensive JSON extraction (does not assume response_format works on free tier)
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_id: str,
        rate_limit_rpm: int = 35,
        max_tokens: int = 8192,
        dry_run: bool = False,
    ) -> None:
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.dry_run = dry_run
        self._min_interval = 60.0 / max(rate_limit_rpm, 1)
        self._last_call_ts = 0.0

        self.total_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.latencies: list[float] = []
        self.client: OpenAIClient | None

        if dry_run:
            self.client = None
        else:
            if OpenAI is None:
                raise ImportError("Install 'openai' (`pip install -r requirements.txt`) for live API calls.")
            self.client = OpenAI(base_url=base_url, api_key=api_key)

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_call_ts
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_call_ts = time.monotonic()

    def chat(
        self,
        system: str,
        user: str,
        *,
        enable_thinking: bool = False,
        reasoning_budget: int = 1024,
        output_tokens: int = 1024,
        temperature: float = 0.3,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
        on_thought: Callable[[str], None] | None = None,
    ) -> LLMResult:
        if self.dry_run:
            return self._mock_response(system, user, on_token=on_token)

        request_max_tokens = (
            max(self.max_tokens, reasoning_budget + output_tokens)
            if enable_thinking
            else min(self.max_tokens, output_tokens)
        )
        extra_body: dict[str, Any] = {
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking,
                "force_nonempty_content": True,
            }
        }
        if enable_thinking:
            extra_body["reasoning_budget"] = reasoning_budget

        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        for attempt in range(5):
            self._pace()
            t0 = time.monotonic()
            try:
                if stream:
                    res = self._stream_call(messages, request_max_tokens, temperature, extra_body, on_token, on_thought)
                else:
                    res = self._sync_call(messages, request_max_tokens, temperature, extra_body)
                res.latency_s = round(time.monotonic() - t0, 2)
                self.total_calls += 1
                self.total_prompt_tokens += res.prompt_tokens
                self.total_completion_tokens += res.completion_tokens
                self.latencies.append(res.latency_s)
                return res
            except RateLimitError as exc:
                headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
                retry_after = float(headers.get("Retry-After", 0) or 0)
                wait = max(retry_after, 2.0 * (2 ** attempt))
                time.sleep(min(wait, 45.0))
            except APIStatusError as exc:
                if getattr(exc, "status_code", 0) in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(min(2.0 * (2 ** attempt), 30.0))
                else:
                    raise

        raise RuntimeError("Nemotron API failed after 5 retries.")

    def _sync_call(
        self,
        messages: list[ChatCompletionMessageParam],
        max_tokens: int,
        temperature: float,
        extra_body: dict[str, Any],
    ) -> LLMResult:
        resp = self._get_client().chat.completions.create(
            model=self.model_id,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        finish_reason = getattr(resp.choices[0], "finish_reason", None)
        if finish_reason == "length":
            logging.getLogger(__name__).warning(
                "NIM response reached max_tokens=%s; generated content may be truncated.",
                max_tokens,
            )
        msg = resp.choices[0].message
        reasoning = getattr(msg, "reasoning_content", None) or ""
        raw_content = msg.content or ""
        clean_content, leaked = strip_think_tags(raw_content)
        if leaked and not reasoning:
            reasoning = leaked
        usage = resp.usage
        return LLMResult(
            content=clean_content.strip(),
            reasoning=reasoning.strip(),
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=0.0,
        )

    def _stream_call(
        self,
        messages: list[ChatCompletionMessageParam],
        max_tokens: int,
        temperature: float,
        extra_body: dict[str, Any],
        on_token: Callable[[str], None] | None,
        on_thought: Callable[[str], None] | None,
    ) -> LLMResult:
        stream_resp = self._get_client().chat.completions.create(
            model=self.model_id,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True},
            extra_body=extra_body,
        )
        content_parts: list[str] = []
        reason_parts: list[str] = []
        p_tok, c_tok = 0, 0
        in_leaked_think = False
        finish_reason: str | None = None

        for chunk in stream_resp:
            if getattr(chunk, "usage", None):
                p_tok = getattr(chunk.usage, "prompt_tokens", 0) or p_tok
                c_tok = getattr(chunk.usage, "completion_tokens", 0) or c_tok
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            finish_reason = getattr(choice, "finish_reason", None) or finish_reason
            delta = choice.delta
            rc = getattr(delta, "reasoning_content", None)
            if rc:
                reason_parts.append(rc)
                if on_thought:
                    on_thought(rc)
            tok = delta.content
            if tok:
                content_parts.append(tok)
                if "<think>" in tok:
                    in_leaked_think = True
                if not in_leaked_think and on_token:
                    on_token(tok)
                if "</think>" in tok:
                    in_leaked_think = False

        if finish_reason == "length":
            logging.getLogger(__name__).warning(
                "NIM streaming response reached max_tokens=%s; generated content may be truncated.",
                max_tokens,
            )
        clean_content, leaked = strip_think_tags("".join(content_parts))
        reasoning = "".join(reason_parts) or leaked
        return LLMResult(
            content=clean_content.strip(),
            reasoning=reasoning.strip(),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_s=0.0,
        )

    def _get_client(self) -> OpenAIClient:
        if self.client is None:
            raise RuntimeError("The OpenAI client is unavailable; live API calls cannot be made.")
        return self.client

    def telemetry(self) -> dict[str, Any]:
        avg_lat = round(sum(self.latencies) / len(self.latencies), 2) if self.latencies else 0.0
        return {
            "model_id": self.model_id,
            "total_calls": self.total_calls,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "avg_latency_s": avg_lat,
        }

    def _mock_response(self, system: str, user: str, on_token: Callable[[str], None] | None = None) -> LLMResult:
        self.total_calls += 1
        if "batch" in system.lower() and "json" in system.lower():
            paths = re.findall(r"FILE:\s*([^\n]+)", user)
            payload = [
                {"file": p.strip(), "role": "Core module (dry-run)", "key_mechanisms": ["parsed AST"], "quality_note": "Offline dry-run summary."}
                for p in paths
            ]
            txt = json.dumps(payload)
        elif "rollup" in system.lower():
            txt = json.dumps({
                "core_purpose": "Dry-run synthetic purpose extracted from local AST.",
                "real_world_usecase": "Demonstrates offline verification without spending NVIDIA credits.",
                "target_users": "Developers testing the pipeline.",
                "architecture_overview": "Modular source files indexed in SQLite.",
                "tech_stack": ["Python"],
                "notable_strengths": ["Clean module layout"],
                "technical_gaps_or_risks": ["Dry-run mode — no live LLM analysis"],
            })
        elif "neutral" in system.lower() and "judging" in system.lower():
            txt = json.dumps({
                "winner_overall": "tie",
                "winner_usecase": "tie",
                "winner_technical": "tie",
                "scores": {
                    "repo_a": {"usecase_impact": 7, "technical_implementation": 7, "code_quality": 7, "evidence_rigor": 8, "total": 29},
                    "repo_b": {"usecase_impact": 7, "technical_implementation": 7, "code_quality": 7, "evidence_rigor": 8, "total": 29},
                },
                "key_concessions_accepted": ["Both sides acknowledged opponent strengths in dry-run."],
                "decisive_evidence": [],
                "verdict_rationale": "Offline dry-run verdict verifying end-to-end LangGraph, SQLite, and PDF pipeline.",
                "caveats": ["Generated in --dry-run mode without live Nemotron inference."],
            })
        else:
            txt = "Dry-run factual argument grounded in local AST symbols. Conceding opponent's modular design where evidenced."
            if on_token:
                on_token(txt)
        return LLMResult(content=txt, reasoning="", prompt_tokens=100, completion_tokens=80, latency_s=0.01)


def strip_think_tags(text: str) -> tuple[str, str]:
    thoughts = re.findall(r"<think>(.*?)</think>", text, flags=re.S)
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "</think>" in cleaned:
        parts = cleaned.split("</think>", 1)
        thoughts.append(parts[0])
        cleaned = parts[1]
    return cleaned.strip(), "\n".join(t.strip() for t in thoughts if t.strip())


def extract_json(text: str) -> Any:
    """Robust JSON extractor for endpoints where response_format is unreliable."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*([\[{].*[\]}])\s*```", text, flags=re.S)
    if fence:
        text = fence.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start = text.find(open_c)
        end = text.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not extract valid JSON from model output: {text[:240]!r}")
