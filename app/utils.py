def extract_clean_context(results, top_k=5):
    raw_matches = results.matches if hasattr(results, "matches") else results.get("matches", [])
    matches = sorted(
        raw_matches,
        key=lambda x: x.score if hasattr(x, "score") else x.get("score", 0),
        reverse=True
    )

    seen = set()
    context = []

    for match in matches:
        metadata = match.metadata if hasattr(match, "metadata") else match.get("metadata", {})
        text = metadata.get("text", "") if isinstance(metadata, dict) else getattr(metadata, "text", "")

        if not text or len(text.strip()) < 50:
            continue
        if text.strip().startswith("."):
            continue

        if text not in seen:
            seen.add(text)
            context.append(text)

        if len(context) >= top_k:
            break

    return context
