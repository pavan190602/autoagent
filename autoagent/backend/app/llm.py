"""Provider-agnostic LLM client with graceful degradation.

Every agent asks an LLM to explain its decisions in natural language.
Provider is picked automatically from whichever API key is configured:

    ANTHROPIC_API_KEY  -> Claude          (paid)
    GEMINI_API_KEY     -> Gemini Flash    (free tier at aistudio.google.com)
    GROQ_API_KEY       -> Groq            (free tier at console.groq.com)

If no key is set, the pipeline still runs end-to-end and explanations
fall back to deterministic templates — the ML never blocks on the LLM.
"""
import logging, time
from . import config

log = logging.getLogger("autoagent.llm")

_provider = None
_client = None

if config.ANTHROPIC_API_KEY:
    try:
        import anthropic
        _client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        _provider = "anthropic"
    except Exception as e:  # pragma: no cover
        log.warning("Anthropic client unavailable: %s", e)
elif config.GEMINI_API_KEY:
    try:
        from google import genai
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
        _provider = "gemini"
    except Exception as e:  # pragma: no cover
        log.warning("Gemini client unavailable: %s", e)
elif config.GROQ_API_KEY:
    _provider = "groq"   # plain HTTPS, no SDK needed

if _provider:
    log.info("LLM provider: %s", _provider)


def _call_anthropic(system, prompt, max_tokens):
    resp = _client.messages.create(
        model=config.ANTHROPIC_MODEL, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def _call_gemini(system, prompt, max_tokens):
    from google.genai import types
    resp = _client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system, max_output_tokens=max_tokens))
    return (resp.text or "").strip()


def _call_groq(system, prompt, max_tokens):
    import requests
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
        json={"model": config.GROQ_MODEL, "max_tokens": max_tokens,
              "messages": [{"role": "system", "content": system},
                           {"role": "user", "content": prompt}]},
        timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


_CALLS = {"anthropic": _call_anthropic, "gemini": _call_gemini, "groq": _call_groq}


def explain(system: str, prompt: str, fallback: str, max_tokens: int = 700) -> str:
    """Return an LLM explanation, or `fallback` if the LLM is unavailable.
    Retries once with backoff on rate limits (free tiers are ~10-30 RPM)."""
    if _provider is None:
        return fallback
    for attempt in (1, 2):
        try:
            return _CALLS[_provider](system, prompt, max_tokens) or fallback
        except Exception as e:
            rate_limited = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
            if rate_limited and attempt == 1:
                log.info("Rate limited, retrying in 10s...")
                time.sleep(10)
                continue
            log.warning("LLM call failed, using fallback: %s", e)
            return fallback
    return fallback


def available() -> bool:
    return _provider is not None


def provider() -> str:
    return _provider or "none"
