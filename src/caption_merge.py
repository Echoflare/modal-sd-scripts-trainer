import re


def merge_caption(existing, generated, mode, separator="\n\n"):
    generated = str(generated or "").strip()
    existing = str(existing or "")
    existing_clean = existing.strip()
    if not generated:
        return existing, "empty"
    if generated == existing_clean:
        return existing, "unchanged"
    if mode in ("append", "prepend") and existing_clean:
        existing_blocks = [block.strip() for block in re.split(r"\n\s*\n", existing) if block.strip()]
        if generated in existing_blocks:
            return existing, "unchanged"
    if mode == "skip" and existing_clean:
        return existing, "unchanged"
    if mode == "overwrite":
        return generated + "\n", "overwritten"
    if mode == "prepend":
        if existing_clean:
            return generated + separator + existing.rstrip() + "\n", "prepended"
        return generated + "\n", "written"
    if existing_clean:
        return existing.rstrip() + separator + generated + "\n", "appended"
    return generated + "\n", "written"
