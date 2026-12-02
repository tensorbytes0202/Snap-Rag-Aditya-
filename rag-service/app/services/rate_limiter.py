"""Demo quotas for guest users.

Guests (user ids starting with "guest-", minted by POST /auth/guest) may ask
GUEST_QUERY_LIMIT questions and upload GUEST_UPLOAD_LIMIT PDFs, and each
visitor (IP) may start GUEST_SESSIONS_PER_IP guest sessions a day. Every
other user is unlimited.

Quota is reserved before the expensive work (consume) and given back if that
work fails (refund), so concurrent requests can't overshoot the limit and an
outage doesn't cost a reviewer a question. Counters live in storage/usage.json
so a restart doesn't reset them.
"""

import uuid
from datetime import date

from app.core.config import settings
from app.storage import get_store
from app.storage.jsonobj import read_json, update_json


GUEST_PREFIX = "guest-"

USAGE_KEY = "usage.json"


class QuotaExceeded(Exception):
    """A guest has used up a demo quota."""


def is_guest(user_id: str) -> bool:

    return user_id.startswith(GUEST_PREFIX)


def _limit(kind: str) -> int:

    return {"queries": settings.GUEST_QUERY_LIMIT, "uploads": settings.GUEST_UPLOAD_LIMIT}[kind]


def _empty() -> dict:

    return {"users": {}, "ip_sessions": {}}


def _load() -> dict:

    data = read_json(get_store(), USAGE_KEY, _empty)

    data.setdefault("users", {})
    data.setdefault("ip_sessions", {})

    return data


def _update(mutate):
    """Apply `mutate(data)` to the counters atomically (compare-and-swap).
    Each call has its own operation id, so a change that was committed but
    whose reply was lost is not applied twice when it is retried."""

    def prepared(data):
        data.setdefault("users", {})
        data.setdefault("ip_sessions", {})
        return mutate(data)

    return update_json(get_store(), USAGE_KEY, prepared, _empty, op_id=uuid.uuid4().hex)


def consume(user_id: str, kind: str) -> None:
    """Reserve one `kind` ("queries" or "uploads"); raises QuotaExceeded
    when a guest has none left. No-op for other users."""

    if not is_guest(user_id):
        return

    def take(data):
        used = data["users"].setdefault(user_id, {}).get(kind, 0)

        if used >= _limit(kind):
            noun = "questions" if kind == "queries" else "PDF uploads"
            raise QuotaExceeded(f"Demo limit reached: you have used all {_limit(kind)} {noun}.")

        data["users"][user_id][kind] = used + 1

    _update(take)


def refund(user_id: str, kind: str) -> None:
    """Give back a reservation whose work failed."""

    if not is_guest(user_id):
        return

    def give_back(data):
        counts = data["users"].get(user_id, {})

        if counts.get(kind, 0) > 0:
            counts[kind] -= 1

    _update(give_back)


def usage(user_id: str) -> dict:

    if not is_guest(user_id):
        return {"guest": False}

    counts = _load()["users"].get(user_id, {})

    return {
        "guest": True,
        "queries_used": counts.get("queries", 0),
        "query_limit": settings.GUEST_QUERY_LIMIT,
        "uploads_used": counts.get("uploads", 0),
        "upload_limit": settings.GUEST_UPLOAD_LIMIT,
        "max_pages": settings.GUEST_MAX_PAGES,
    }


def start_guest_session(ip: str) -> bool:
    """Count a new guest session for `ip`; False once today's cap is hit."""

    today = date.today().isoformat()
    key = f"{today}|{ip}"

    def start(data):

        # Keep only today's counters.
        sessions = {k: v for k, v in data["ip_sessions"].items() if k.startswith(today + "|")}

        if sessions.get(key, 0) >= settings.GUEST_SESSIONS_PER_IP:
            return False

        sessions[key] = sessions.get(key, 0) + 1
        data["ip_sessions"] = sessions

        return True

    return _update(start)
