"""Serve the latest scene snapshot over HTTP, so other engines can follow it.

    server = SceneServer(port=8765)        # starts a background thread
    ...
    server.publish(scene.snapshot())        # call every few frames from your loop

Endpoints (GET):
    /scene.json    the snapshot in the gpux convention (any engine)
    /roblox.json   the same scene, already converted for Roblox
    /health        "ok"

The loop never waits for the network: publish() only swaps a bytes object.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..adapters import roblox


class SceneServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765,
                 meters_per_stud: float = roblox.cv.DEFAULT_METERS_PER_STUD):
        self.meters_per_stud = meters_per_stud
        self._payloads: dict[str, bytes] = {"/scene.json": b"{}", "/roblox.json": b"{}"}
        self._lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 (http.server naming)
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    body, ctype = b"ok", "text/plain"
                else:
                    with server._lock:
                        body = server._payloads.get(path)
                    ctype = "application/json"
                if body is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):  # keep the console quiet
                pass

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self.address = self._httpd.server_address
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://{self.address[0]}:{self.address[1]}"

    def publish(self, snapshot: dict) -> None:
        scene_bytes = json.dumps(snapshot, separators=(",", ":")).encode()
        rbx = roblox.to_roblox(snapshot, self.meters_per_stud)
        rbx_bytes = json.dumps(rbx, separators=(",", ":")).encode()
        with self._lock:
            self._payloads["/scene.json"] = scene_bytes
            self._payloads["/roblox.json"] = rbx_bytes

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
