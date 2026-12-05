"""HTTP face of the mock market, plus a tiny CLI: `python -m nvda.mock_market`."""
from __future__ import annotations

import argparse
import threading

import uvicorn
from fastapi import FastAPI, Request, Response as HttpResponse
from fastapi.responses import JSONResponse

from nvda.mock_market.market import MockMarket, Scenario
from nvda.mock_market.scenarios import build_bars


def create_app(market: MockMarket) -> FastAPI:
    app = FastAPI(title="NVDA mock market (simulated data)")

    @app.post("/_control/{action}")
    def control(action: str) -> dict[str, str]:
        {"release": market.release_next, "close": market.close_event, "finish": market.finish}[action]()
        return {"phase": market.phase}

    @app.api_route("/{path:path}", methods=["GET", "POST"])
    async def proxy(path: str, request: Request) -> HttpResponse:
        out = market.handle(request.method, "/" + path, dict(request.query_params), dict(request.headers), await request.body())
        return JSONResponse(out.body, status_code=out.status, headers=dict(out.headers))

    return app


def default_market(*, n_events: int, window: float, shift_after: int | None, roll_no: str, token: str, session_id: str) -> MockMarket:
    warmup = 200
    scenario = Scenario(
        malformed={1: ["negative_volume"], 3: ["null_close"]},
        faults={"/v1/predictions": [(503, None), (429, 1)]},
    )
    return MockMarket(
        build_bars(warmup_rows=warmup, n_events=n_events, shift_after=shift_after),
        warmup_rows=warmup, n_events=n_events, roll_no=roll_no, token=token, session_id=session_id,
        event_window_seconds=window, scenario=scenario,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Mock instructor market API (simulated data)")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--events", type=int, default=8)
    parser.add_argument("--window", type=float, default=90.0, help="seconds each event stays OPEN")
    parser.add_argument("--gap", type=float, default=5.0, help="seconds between auto releases (0 = manual via /_control)")
    parser.add_argument("--shift-after", type=int, default=None, help="event index where the regime shifts")
    parser.add_argument("--roll-no", default="22I-0000")
    parser.add_argument("--token", default="mock-token")
    parser.add_argument("--session-id", default="mock-session")
    args = parser.parse_args()
    market = default_market(n_events=args.events, window=args.window, shift_after=args.shift_after,
                            roll_no=args.roll_no, token=args.token, session_id=args.session_id)
    if args.gap > 0:
        stop = threading.Event()

        def release_loop() -> None:
            while not stop.wait(args.gap) and market.phase != "FINISHED":
                market.release_next()

        threading.Thread(target=release_loop, daemon=True).start()
    uvicorn.run(create_app(market), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
