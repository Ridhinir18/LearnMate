# test_keys.py
# Run this once:   python test_keys.py
# It sends a small message to every free model and tells you which ones work
# with YOUR keys. Models that say FAILED are simply skipped by the app.

from openai import OpenAI
from llm_helper import get_provider_list, call_one_model

providers = get_provider_list()

if len(providers) == 0:
    print("No keys found in .env. Add GROQ_API_KEY and/or GEMINI_API_KEY first.")
else:
    working = 0
    not_found_urls = {}   # providers which said "model not found"

    for p in providers:
        try:
            reply = call_one_model(
                p,
                [{"role": "user", "content": "Reply with only the word OK"}],
                max_tokens=50,
            )
            print("WORKS   ", p["name"], "|", p["model"], "| reply:", reply[:30])
            working += 1
        except Exception as e:
            text = str(e)
            print("FAILED  ", p["name"], "|", p["model"], "|", text[:120])
            if "404" in text or "not exist" in text or "not found" in text.lower():
                not_found_urls[p["url"]] = p["key"]

    print()
    print(working, "of", len(providers), "models are working.")

    # if a model name was not found, show the names that really exist for your key
    for url, key in not_found_urls.items():
        try:
            client = OpenAI(base_url=url, api_key=key, timeout=30)
            names = sorted([m.id for m in client.models.list().data])
            print()
            print("Model names available on", url)
            for n in names:
                print("   ", n)
            print("Copy a name from this list into .env (GROQ_MODEL, GEMINI_MODEL ...).")
        except Exception as e:
            print("Could not read the model list:", str(e)[:100])

    if working == 0:
        print("Check: key copied correctly? no extra spaces? model name still exists on the provider site?")
