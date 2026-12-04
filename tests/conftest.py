"""Shared fixtures. `server` runs the real HTTP server once per test session, in a background thread on a free port,
with a small cache (64 blocks of 16) and max_num_seqs=2 so that some requests queue."""
import socket
import threading
import time
from pathlib import Path

import pytest
import torch
import uvicorn

WEIGHTS = Path(__file__).parent.parent / "weights" / "Qwen3-0.6B"


@pytest.fixture(scope="session")
def server():
    from engine.server import create_app

    app = create_app(WEIGHTS, "cpu", torch.float32, num_blocks=64, block_size=16, max_num_seqs=2)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    while not srv.started:
        time.sleep(0.05)
    yield app, f"http://127.0.0.1:{port}"
    srv.should_exit = True
    thread.join()
