"""Bound Gemini usage per client on a single API process."""

import os
from collections import OrderedDict, deque
from collections.abc import Callable
from ipaddress import IPv6Address, ip_address
from math import ceil
from threading import Lock
from time import monotonic

from fastapi import HTTPException, Request

REQUEST_LIMIT = 5
WINDOW_SECONDS = 60
MAX_CLIENTS = 4096


def _normalize_ip(value: str) -> str | None:
    if "%" in value:
        return None
    try:
        address = ip_address(value.strip())
    except ValueError:
        return None
    if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
        return str(address.ipv4_mapped)
    return str(address)


def client_key(request: Request) -> str:
    """Trust the edge IP only on the explicitly configured public Render Free service."""
    if (
        os.getenv("RENDER") == "true"
        and os.getenv("TRUST_RENDER_FREE_PROXY") == "true"
    ):
        # Public Render Free ingress passes through Cloudflare. Unknown edge
        # addresses share one bucket; never fall back to a caller-selected header.
        edge_ips = request.headers.getlist("CF-Connecting-IP")
        return (_normalize_ip(edge_ips[0]) if len(edge_ips) == 1 else None) or "unknown"

    peer = _normalize_ip(request.client.host) if request.client else None
    return peer or "unknown"


class AIRateLimiter:
    """Track accepted requests in a bounded sliding window per IP."""

    def __init__(
        self, *, clock: Callable[[], float] = monotonic, max_clients: int = MAX_CLIENTS
    ) -> None:
        if max_clients < 1:
            raise ValueError("max_clients must be positive")
        self._clock = clock
        self._max_clients = max_clients
        self._clients: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = Lock()

    def retry_after(self, key: str) -> int | None:
        """Consume one allowed request, or return the seconds until retry."""
        with self._lock:
            now = self._clock()
            cutoff = now - WINDOW_SECONDS
            # Buckets are ordered by their most recent accepted request.
            while self._clients:
                oldest = next(iter(self._clients.values()))
                if oldest[-1] > cutoff:
                    break
                self._clients.popitem(last=False)

            requests = self._clients.get(key)
            if requests is None:
                if len(self._clients) >= self._max_clients:
                    earliest_expiry = next(iter(self._clients.values()))[-1] + WINDOW_SECONDS
                    return max(1, ceil(earliest_expiry - now))
                requests = self._clients[key] = deque()

            while requests and requests[0] <= cutoff:
                requests.popleft()
            if len(requests) >= REQUEST_LIMIT:
                return max(1, ceil(requests[0] + WINDOW_SECONDS - now))

            requests.append(now)
            self._clients.move_to_end(key)
            return None


limiter = AIRateLimiter()


def enforce_ai_rate_limit(request: Request) -> None:
    """Reject over-limit AI requests before the endpoint calls Gemini."""
    retry_after = limiter.retry_after(client_key(request))
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many AI requests. Try again after the indicated wait.",
            headers={"Retry-After": str(retry_after)},
        )
