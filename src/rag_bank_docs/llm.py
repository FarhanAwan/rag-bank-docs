"""LLM wrapper, copied from agent-from-scratch/day03/llm.py (same course, Day 3).

The RAG code never talks to a model directly. It calls LLM.generate(messages) and gets back a
Response (content, reasoning, tool_call, metadata). Swapping the model is a config change.

Providers (choose with the env var LLM_PROVIDER, model with LLM_MODEL):
    ollama  (default) local model via Ollama's OpenAI-compatible endpoint. No key, no bill,
            policy text stays on this machine.  Setup: install Ollama, then `ollama pull gemma4:e4b`
    claude  Claude API, model claude-sonnet-5-5, via the official `anthropic` SDK.
            Setup: `pip install anthropic` and set ANTHROPIC_API_KEY. Paid per token, and the
            retrieved policy text leaves the machine: get the bank's approval first.
    fake    offline stand-in for demos and tests (here: the extractive answerer in answer.py)

make_llm() falls back to "fake" when the chosen provider is not reachable.
"""
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field

# USD per 1M tokens: (input, output). Local models have no per-token bill.
# Prices change: check the provider's pricing page before you quote a client.
PRICES = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5-5": (4.00, 20.00),
}
DEFAULT_MODELS = {"ollama": "gemma4:e4b", "claude": "claude-sonnet-5-5", "fake": "fake-llm"}


@dataclass
class Response:
    """What every provider returns, in one shape."""
    content: str = ""
    reasoning: str | None = None      # Ch 3: the model's thinking text (if any)
    tool_call: dict | None = None     # Ch 5: native tool call (if any)
    metadata: dict = field(default_factory=dict)   # model, tokens, cost


def estimate_tokens(text):
    """Rough count without a tokenizer: about 4 characters per token for English.
    Roman Urdu, numbers and code usually need MORE tokens; trust the provider's usage."""
    return max(1, round(len(text) / 4)) if text else 0


def estimate_cost(model, prompt_tokens, completion_tokens):
    """USD for one call. Output tokens cost more than input tokens (5x for Claude).
    The reply can name a dated id or a fallback model: a paid call must never show as $0."""
    known = next((name for name in PRICES if model.startswith(name)), None)
    if known:
        price_in, price_out = PRICES[known]
    elif model.startswith("claude"):
        price_in, price_out = max(PRICES.values())      # not in the table: use the highest price we know
    else:
        price_in, price_out = 0.0, 0.0                  # local or fake model
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000


class LLM:
    """One door to many models. The agent only knows generate()."""

    def __init__(self, provider=None, model=None, base_url="http://localhost:11434/v1",
                 api_key="no_key", think=False, fake_fn=None, max_tokens=16000, timeout=180):
        self.provider = provider or os.environ.get("LLM_PROVIDER", "ollama")
        if self.provider not in DEFAULT_MODELS:
            raise ValueError(f"Unknown provider {self.provider!r}; use ollama, claude or fake")
        self.model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODELS[self.provider]
        self.base_url = base_url
        self.api_key = api_key
        self.think = think            # False: thinking off (as in the book; turned on in Ch 3)
        self.fake_fn = fake_fn
        self.max_tokens = max_tokens
        self.timeout = timeout

    # ------------------------------------------------------------ public
    def generate(self, messages, tools=None):
        """messages: [{"role": "system"|"user"|"assistant", "content": "..."}] -> Response"""
        if self.provider == "ollama":
            return self._ollama(messages, tools)
        if self.provider == "claude":
            return self._claude(messages)
        return self._fake(messages)

    def count_tokens(self, messages):
        """Input tokens BEFORE sending (budget check). Exact for Claude, estimate otherwise."""
        if self.provider == "claude":
            import anthropic
            system, chat = _split_system(messages)
            kwargs = {"model": self.model, "messages": chat}
            if system:
                kwargs["system"] = system
            return anthropic.Anthropic().messages.count_tokens(**kwargs).input_tokens
        return sum(estimate_tokens(m["content"]) + 4 for m in messages)   # +4: tokens for the role label

    # ------------------------------------------------------------ providers
    def _ollama(self, messages, tools):
        """POST to the OpenAI-compatible /chat/completions endpoint (stdlib only)."""
        body = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = tools
        if not self.think:
            body["reasoning_effort"] = "none"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        message = data["choices"][0]["message"]          # usually there is only one answer
        tool_calls = message.get("tool_calls")
        usage = data.get("usage", {})
        return Response(
            content=message.get("content") or "",
            reasoning=message.get("reasoning"),
            tool_call=tool_calls[0] if tool_calls else None,
            metadata=self._meta(data.get("model", self.model),
                                usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)),
        )

    def _claude(self, messages):
        """Claude Messages API through the official SDK (optional dependency)."""
        import anthropic
        system, chat = _split_system(messages)
        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": chat,
            # if the model refuses for a policy reason, the server retries on a fallback model by itself
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if system:
            kwargs["system"] = system                    # Claude takes the system prompt as a separate field
        resp = anthropic.Anthropic().beta.messages.create(**kwargs)
        text = "".join(block.text for block in resp.content if block.type == "text")
        if resp.stop_reason == "refusal":
            text = text or "[The model declined this request.]"
        meta = self._meta(resp.model, resp.usage.input_tokens, resp.usage.output_tokens)
        meta["stop_reason"] = resp.stop_reason
        return Response(content=text, metadata=meta)

    def _fake(self, messages):
        """Offline brain. Token numbers are estimates, marked as such."""
        if self.fake_fn:
            text = self.fake_fn(messages)
        else:
            last = next(m["content"] for m in reversed(messages) if m["role"] == "user")
            text = f"(fake LLM) I received: {last}"
        meta = self._meta(self.model, self.count_tokens(messages), estimate_tokens(text))
        meta["estimated"] = True
        return Response(content=text, metadata=meta)

    def _meta(self, model, prompt_tokens, completion_tokens):
        return {
            "provider": self.provider,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": estimate_cost(model, prompt_tokens, completion_tokens),
        }


def _split_system(messages):
    """OpenAI style keeps the system prompt inside messages; Claude wants it separately."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    chat = [{"role": m["role"], "content": m["content"]}
            for m in messages if m["role"] in ("user", "assistant")]
    return system, chat



def _pick_ollama_model(base_url, wanted):
    """Ask Ollama which models are pulled. If `wanted` is missing, say so and use the first chat model.

    Without this check a missing tag (e.g. gemma4:e4b when only gemma4:latest is pulled) ends in a
    bare "HTTP Error 404" deep inside generate().
    """
    with urllib.request.urlopen(f"{base_url}/models", timeout=2) as resp:
        names = [m["id"] for m in json.loads(resp.read()).get("data", [])]
    def same(a, b):                                   # "gemma4" == "gemma4:latest"
        return a == b or f"{a}:latest" == b or a == f"{b}:latest"
    if any(same(wanted, n) for n in names):
        return next(n for n in names if same(wanted, n))
    chat = [n for n in names if "embed" not in n.lower()]   # embedding models cannot chat
    if not chat:
        raise RuntimeError(f"no chat model pulled in Ollama; run: ollama pull {wanted}")
    print(f"[llm] model '{wanted}' is not pulled in Ollama (have: {', '.join(names)}); "
          f"using '{chat[0]}'. Set LLM_MODEL to choose another.")
    return chat[0]

def make_llm(**kwargs):
    """Pick the provider from LLM_PROVIDER; fall back to the fake LLM if it is not reachable."""
    llm = LLM(**{k: v for k, v in kwargs.items() if k != "fake_fn"})
    try:
        if llm.provider == "ollama":
            llm.model = _pick_ollama_model(llm.base_url, llm.model)
        elif llm.provider == "claude":
            import anthropic  # noqa: F401
            if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
        else:
            llm.fake_fn = kwargs.get("fake_fn")
        return llm
    except (OSError, ImportError, RuntimeError) as err:
        print(f"[llm] {llm.provider} not available ({err}); using the fake LLM instead.")
        return LLM(provider="fake", fake_fn=kwargs.get("fake_fn"))
