

import os
import re
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def get_provider_list():
    """Make a list of free models whose API key is present in the .env file."""

    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    groq_url = "https://api.groq.com/openai/v1"
    gemini_url = "https://generativelanguage.googleapis.com/v1beta/openai/"

    # Free limits are counted PER MODEL, so more models = more free requests.
    all_models = [
        {"name": "groq-1", "key": groq_key, "url": groq_url,
         "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")},
        {"name": "gemini-1", "key": gemini_key, "url": gemini_url,
         "model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")},
        {"name": "groq-2", "key": groq_key, "url": groq_url,
         "model": os.getenv("GROQ_MODEL_2", "openai/gpt-oss-20b")},
        {"name": "gemini-2", "key": gemini_key, "url": gemini_url,
         "model": os.getenv("GEMINI_MODEL_2", "gemini-3.6-flash")},
        {"name": "groq-3", "key": groq_key, "url": groq_url,
         "model": os.getenv("GROQ_MODEL_3", "qwen/qwen3.8-27b")},
    ]

    available = []
    for m in all_models:
        if m["key"]:
            available.append(m)
    return available


def call_one_model(p, messages, json_mode=False, temperature=0.2, max_tokens=800):
    """Call exactly one model of the list. Returns the answer text (or raises error)."""
    client = OpenAI(base_url=p["url"], api_key=p["key"], timeout=60)

    extra = {}
    if json_mode:
        extra["response_format"] = {"type": "json_object"}

    # gpt-oss models on Groq think a lot. "low" keeps the thinking short.
    if "gpt-oss" in p["model"]:
        extra["reasoning_effort"] = "low"

    # Some models think first and the thinking also uses tokens. If the limit is
    # too small the real answer comes out empty. So we add extra room.
    response = client.chat.completions.create(
        model=p["model"],
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens + 2000,
        **extra,
    )
    answer = response.choices[0].message.content or ""

    # remove the thinking part if the model sends it inside the answer
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL)

    if not answer.strip():
        # tell us WHY it is empty (helps to find the problem)
        reason = response.choices[0].finish_reason
        used = getattr(response.usage, "completion_tokens", "?") if response.usage else "?"
        raise Exception("empty answer (finish_reason=" + str(reason) + ", tokens used=" + str(used) + ")")
    return answer.strip()


def ask_llm(messages, json_mode=False, temperature=0.2, max_tokens=800):
    """
    messages  : list like [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
    json_mode : True when we want the answer in JSON format
    Returns the answer text. Raises an error only if ALL free models fail.
    """
    providers = get_provider_list()
    if len(providers) == 0:
        raise Exception("No LLM key found. Add GROQ_API_KEY (or GEMINI_API_KEY) in the .env file.")

    error_list = []

    for p in providers:
        try:
            return call_one_model(p, messages, json_mode, temperature, max_tokens)
        except Exception as e:
            print("[LLM] " + p["name"] + " (" + p["model"] + ") failed -> " + str(e)[:200])
            error_list.append(p["name"] + ": " + str(e)[:200])

    raise Exception("All free LLM models failed (limit may be finished). " + " | ".join(error_list))
