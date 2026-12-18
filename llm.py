"""LLM layer: builds a grounded prompt and calls Claude (default) or Gemini."""

import config

NO_ANSWER = "Sorry, I couldn't find that in the documents."

SYSTEM_PROMPT = f"""You answer questions using ONLY the document excerpts provided.
Rules:
- If the excerpts don't contain the answer, reply exactly: "{NO_ANSWER}"
- Don't use outside knowledge and don't guess.
- Cite the excerpts you used like [1], [2].
- Be concise."""


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{i}] (source: {c['source']}, chunk {c['chunk_no']})\n{c['text']}" for i, c in enumerate(chunks, 1)
    )
    return f"Document excerpts:\n\n{context}\n\nQuestion: {question}"


def ask_claude(prompt: str) -> str:
    if not config.ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is not set in .env")
    import anthropic

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    response = client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=config.MAX_ANSWER_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in response.content if block.type == "text").strip()


def ask_gemini(prompt: str) -> str:
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT,
                                           max_output_tokens=config.MAX_ANSWER_TOKENS),
    )
    return (response.text or "").strip()


PROVIDERS = {"claude": ask_claude, "gemini": ask_gemini}


def answer(question: str, chunks: list[dict]) -> str:
    if not chunks:
        return NO_ANSWER       # nothing retrieved -> don't even call the LLM
    try:
        ask = PROVIDERS[config.LLM_PROVIDER]
    except KeyError:
        raise RuntimeError(f"Unknown LLM_PROVIDER '{config.LLM_PROVIDER}' (use: {', '.join(PROVIDERS)})")
    return ask(build_prompt(question, chunks))
