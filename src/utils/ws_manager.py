"""
WebSocket Connection & Keep-Alive Manager for Azure App Service (F1 Free Tier).

Provides:
1. Shared active-connection registry enforcing MAX_WS_CONNECTIONS (default: 5)
   with HTTP/WebSocket close code 1013 ("Server busy, try again shortly").
2. Per-connection keep-alive ping tasks (zero cost when idle; no global timers).
3. Configurable idle timeout constant (600s) for receive loops.
"""

import asyncio
import json
import os
from typing import Set

from fastapi import WebSocket

from src.logger import logging

# Configurable cap for concurrent WebSockets (Azure F1 hard cap is 5)
MAX_WS_CONNECTIONS = int(os.getenv("MAX_WS_CONNECTIONS", "5"))

# Keep-alive interval well below Azure App Service's 230s load balancer timeout
WS_PING_INTERVAL_SECONDS = 35

# Auto-disconnect idle sockets after 10 minutes to free connection slots
WS_IDLE_TIMEOUT_SECONDS = 600.0

_ACTIVE_CONNECTIONS: Set[WebSocket] = set()
_CONNECTIONS_LOCK = asyncio.Lock()


async def register_ws_connection(websocket: WebSocket) -> bool:
    """
    Attempts to register an incoming WebSocket against the shared capacity limit.
    If MAX_WS_CONNECTIONS is already reached, rejects cleanly with close code 1013
    and returns False. Otherwise adds the socket and returns True.
    """
    async with _CONNECTIONS_LOCK:
        if len(_ACTIVE_CONNECTIONS) >= MAX_WS_CONNECTIONS:
            logging.warning(
                "[WS Manager] Active connection limit reached (%d/%d). Rejecting with code 1013.",
                len(_ACTIVE_CONNECTIONS),
                MAX_WS_CONNECTIONS,
            )
            try:
                await websocket.close(code=1013, reason="Server busy, try again shortly")
            except Exception:
                pass
            return False

        _ACTIVE_CONNECTIONS.add(websocket)
        logging.info(
            "[WS Manager] Connection registered (%d/%d active).",
            len(_ACTIVE_CONNECTIONS),
            MAX_WS_CONNECTIONS,
        )
        return True


async def unregister_ws_connection(websocket: WebSocket) -> None:
    """Removes a WebSocket from the active registry if present."""
    async with _CONNECTIONS_LOCK:
        _ACTIVE_CONNECTIONS.discard(websocket)
        logging.info(
            "[WS Manager] Connection released (%d/%d active).",
            len(_ACTIVE_CONNECTIONS),
            MAX_WS_CONNECTIONS,
        )


def spawn_ws_ping_task(websocket: WebSocket) -> asyncio.Task:
    """
    Spawns a per-connection asyncio task that sends {"type": "ping"} every 35s
    only while this connection is open. Guarantees 0 pings when 0 users are connected.
    """
    async def _keepalive_loop() -> None:
        try:
            while True:
                await asyncio.sleep(WS_PING_INTERVAL_SECONDS)
                await websocket.send_text(json.dumps({"type": "ping"}))
        except asyncio.CancelledError:
            pass
        except Exception:
            # Connection closed or errored while sending ping; loop ends cleanly
            pass

    return asyncio.create_task(_keepalive_loop())
