"""Canonical group identifiers shared by binding, translation and compilation."""
import re


def sanitize_uid(raw: str, fallback: str = "Obj") -> str:
    """Coerce a label to a Scenon identifier of at most 40 ASCII characters."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw or "").strip()).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"{fallback}_{cleaned}" if cleaned else fallback
    cleaned = cleaned[:40]
    if cleaned.lower() in {"world", "room", "entry", "lightandair"}:
        cleaned = f"Item_{cleaned}"
    return cleaned
