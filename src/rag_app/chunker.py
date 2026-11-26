import tiktoken


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100
) -> list[dict]:

    if not isinstance(text, str):
        raise TypeError("text должен быть строкой")

    if chunk_size <= 0:
        raise ValueError("chunk_size должен быть больше 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Некорректный overlap")

    if not text.strip():
        return []

    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode_ordinary(text)

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(tokens), step):
        end = min(start + chunk_size, len(tokens))

        chunks.append({
            "chunk_id": len(chunks),
            "text": tokenizer.decode(tokens[start:end]),
            "start_token": start,
            "end_token": end
        })

        if end == len(tokens):
            break

    return chunks