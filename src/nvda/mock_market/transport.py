"""Connect an httpx client straight to a MockMarket (no sockets) for fast deterministic tests."""
from __future__ import annotations

import httpx

from nvda.mock_market.market import MockMarket

BASE_URL = "http://mock.market"


def mock_transport(market: MockMarket) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        out = market.handle(request.method, request.url.path, dict(request.url.params), dict(request.headers), request.content)
        return httpx.Response(out.status, json=out.body, headers=dict(out.headers))

    return httpx.MockTransport(handler)
