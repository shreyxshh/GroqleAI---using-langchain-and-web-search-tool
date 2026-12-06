"""Chat history CRUD, persisted to a local JSON file (chat_history.json)."""

import json
import os
import uuid
from datetime import datetime
from pathlib import Path

HISTORY_FILE = Path(__file__).parent / "chat_history.json"
DEFAULT_TITLE = "New chat"
TITLE_MAX = 40


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _load():
    """Return {conversation_id: conversation}. A corrupted file is backed up, not crashed on."""
    if not HISTORY_FILE.exists():
        return {}
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        try:
            os.replace(HISTORY_FILE, HISTORY_FILE.with_suffix(".json.bak"))
        except OSError:
            pass
        return {}


def _save(data):
    """Write to a temp file first, then swap it in, so a crash can't corrupt history."""
    tmp = HISTORY_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, HISTORY_FILE)


def make_title(text):
    """Auto-generate a title from the first user message."""
    clean = " ".join(text.split())
    return clean if len(clean) <= TITLE_MAX else clean[:TITLE_MAX - 1].rstrip() + "…"


def create_conversation():
    data = _load()
    cid = uuid.uuid4().hex
    data[cid] = {"id": cid, "title": DEFAULT_TITLE, "created_at": _now(), "updated_at": _now(), "messages": []}
    _save(data)
    return cid


def get_conversation(cid):
    return _load().get(cid)


def list_conversations(query=""):
    """Newest activity first. The optional query matches titles and message text."""
    convs = sorted(_load().values(), key=lambda c: c["updated_at"], reverse=True)
    q = query.strip().lower()
    if not q:
        return convs
    return [c for c in convs
            if q in c["title"].lower() or any(q in m["content"].lower() for m in c["messages"])]


def add_message(cid, role, content, **extras):
    """Append a message (extras: sources, queries, warnings). Auto-titles on the first user message."""
    data = _load()
    conv = data.get(cid)
    if conv is None:
        return
    if role == "user" and not conv["messages"] and conv["title"] == DEFAULT_TITLE:
        conv["title"] = make_title(content)
    conv["messages"].append({"role": role, "content": content, "timestamp": _now(), **extras})
    conv["updated_at"] = _now()
    _save(data)


def rename_conversation(cid, title):
    data = _load()
    if cid in data and title.strip():
        data[cid]["title"] = title.strip()[:80]
        _save(data)


def delete_conversation(cid):
    data = _load()
    if data.pop(cid, None) is not None:   # only this conversation is touched
        _save(data)


def clear_messages(cid):
    data = _load()
    if cid in data:
        data[cid]["messages"] = []
        data[cid]["updated_at"] = _now()
        _save(data)


def clear_all():
    _save({})
