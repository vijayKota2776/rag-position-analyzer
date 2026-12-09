"""Configurable multi-provider LLM client (OpenAI, Anthropic, Google Gemini).

API keys are read strictly from user-supplied session input, Streamlit secrets, or environment
variables—never hardcoded or persisted into source control.
"""

from dataclasses import dataclass
import os
import time
from typing import Dict, Optional
from dotenv import load_dotenv

load_dotenv(override=False)


PROVIDER_DEFAULT_MODELS: Dict[str, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "gemini": "gemini-2.5-flash",
}

PROVIDER_ENV_VARS: Dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response and usage metrics across LLM providers."""

    provider: str
    model: str
    text: str
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    latency_ms: float


def resolve_api_key(provider: str, explicit_key: Optional[str] = None) -> Optional[str]:
    """Resolve API key from explicit input, Streamlit secrets, or environment variables."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()

    env_var = PROVIDER_ENV_VARS.get(provider.lower(), "")
    if env_var and os.getenv(env_var):
        return os.getenv(env_var)

    try:
        import streamlit as st

        if env_var in st.secrets:
            val = str(st.secrets[env_var]).strip()
            if val:
                return val
    except Exception:
        pass
    return None


def call_llm(
    provider: str,
    system_prompt: str,
    user_prompt: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.0,
) -> LLMResponse:
    """Invoke the configured LLM provider and return normalized text + token usage."""
    norm_provider = provider.lower().strip()
    if norm_provider not in PROVIDER_DEFAULT_MODELS:
        raise ValueError(f"Unsupported provider '{provider}'. Choose from openai, anthropic, gemini.")

    resolved_key = resolve_api_key(norm_provider, api_key)
    if not resolved_key:
        env_var = PROVIDER_ENV_VARS[norm_provider]
        raise RuntimeError(
            f"No API key found for '{norm_provider}'. Provide it in the sidebar, "
            f"set {env_var}, or configure .streamlit/secrets.toml."
        )

    chosen_model = (model or PROVIDER_DEFAULT_MODELS[norm_provider]).strip()
    t0 = time.perf_counter()

    if norm_provider == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=resolved_key)
        resp = client.chat.completions.create(
            model=chosen_model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", None) if usage else None
        out_tok = getattr(usage, "completion_tokens", None) if usage else None

    elif norm_provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=resolved_key)
        resp = client.messages.create(
            model=chosen_model,
            max_tokens=512,
            temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = "".join(block.text for block in resp.content if hasattr(block, "text"))
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "input_tokens", None) if usage else None
        out_tok = getattr(usage, "output_tokens", None) if usage else None

    else:  # gemini
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=resolved_key)
        resp = client.models.generate_content(
            model=chosen_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        text = resp.text or ""
        meta = getattr(resp, "usage_metadata", None)
        in_tok = getattr(meta, "prompt_token_count", None) if meta else None
        out_tok = getattr(meta, "candidates_token_count", None) if meta else None

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return LLMResponse(
        provider=norm_provider,
        model=chosen_model,
        text=text.strip(),
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency_ms=latency_ms,
    )
