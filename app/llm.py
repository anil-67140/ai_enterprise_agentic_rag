from openai import OpenAI

from app.config import settings


def chat(system: str, user: str) -> str:
    """Any OpenAI-compatible server works: Ollama, Groq, and so on."""
    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key, timeout=300)
    # Small local "thinking" models are very slow on CPU unless thinking is off.
    extra = {"reasoning_effort": "none"} if "11434" in settings.llm_base_url else {}
    reply = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0.1,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        extra_body=extra,
    )
    return (reply.choices[0].message.content or "").strip()
