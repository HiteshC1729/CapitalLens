"""HTTP client tests against a real local server (no external network)."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from capitallens.config.sources import HostPolicy, HttpPolicy
from capitallens.ingestion.http import BlockedUrlError, FetchError, HttpClient

STATE: dict = {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def do_GET(self):  # noqa: N802
        STATE["hits"] = STATE.get("hits", 0) + 1
        path = self.path
        if path == "/ok":
            self._send(200, b"hello")
        elif path == "/flaky":
            if STATE["hits"] < 3:
                self._send(503, b"busy")
            else:
                self._send(200, b"recovered")
        elif path == "/always500":
            self._send(500, b"boom")
        elif path == "/404":
            self._send(404, b"nope")
        elif path == "/big":
            self._send(200, b"x" * 5000)
        elif path == "/redirect-out":
            self.send_response(302)
            self.send_header("Location", "http://evil.example.invalid/steal")
            self.end_headers()
        elif path == "/slow":
            time.sleep(1.0)
            self._send(200, b"late")
        else:
            self._send(404, b"?")

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length", 0))
        self._send(200, self.rfile.read(n))

    def _send(self, code: int, body: bytes):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server() -> Iterator[str]:
    STATE.clear()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def client(sleeps: list[float], **policy) -> HttpClient:
    pol = HttpPolicy(timeout_seconds=0.3, max_retries=3, backoff_base_seconds=1, **policy)
    return HttpClient(
        pol,
        {"127.0.0.1": HostPolicy(min_interval_seconds=0)},
        allow_http_for_tests=True,
        sleep=sleeps.append,
    )


def test_get_ok(server):
    r = client([]).get(server + "/ok")
    assert r.status == 200 and r.body == b"hello"


def test_retries_transient_errors_with_exponential_backoff(server):
    sleeps: list[float] = []
    r = client(sleeps).get(server + "/flaky")
    assert r.body == b"recovered"
    assert sleeps == [1, 2]  # backoff_base * 2**(attempt-1)


def test_gives_up_after_max_retries(server):
    sleeps: list[float] = []
    with pytest.raises(FetchError, match="giving up after 4 attempts"):
        client(sleeps).get(server + "/always500")
    assert len(sleeps) == 3 and STATE["hits"] == 4


def test_non_retryable_status_fails_immediately(server):
    sleeps: list[float] = []
    with pytest.raises(FetchError, match="HTTP 404"):
        client(sleeps).get(server + "/404")
    assert sleeps == [] and STATE["hits"] == 1


def test_size_limit_enforced(server):
    with pytest.raises(FetchError, match="exceed"):
        client([]).get(server + "/big", max_bytes=1000)


def test_timeout_is_retried_then_fails(server):
    sleeps: list[float] = []
    with pytest.raises(FetchError, match="giving up"):
        client(sleeps).get(server + "/slow")
    assert len(sleeps) == 3


def test_redirect_to_unlisted_host_is_blocked(server):
    with pytest.raises(BlockedUrlError):
        client([]).get(server + "/redirect-out")


def test_unlisted_host_and_http_scheme_blocked():
    strict = HttpClient(HttpPolicy(), {"fred.stlouisfed.org": HostPolicy()})
    with pytest.raises(BlockedUrlError):
        strict.get("https://example.com/x")
    with pytest.raises(BlockedUrlError):
        strict.get("http://fred.stlouisfed.org/x")
    with pytest.raises(BlockedUrlError):
        strict.get("file:///etc/passwd")


def test_post_form_roundtrip(server):
    assert client([]).post_form(server + "/echo", b"a=1&b=2").body == b"a=1&b=2"


def test_per_host_rate_limit_waits():
    sleeps: list[float] = []
    now = [100.0]
    c = HttpClient(
        HttpPolicy(),
        {"127.0.0.1": HostPolicy(min_interval_seconds=2.0)},
        allow_http_for_tests=True,
        sleep=lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s))[0],
        clock=lambda: now[0],
    )
    c._throttle("127.0.0.1")
    now[0] += 0.5
    c._throttle("127.0.0.1")
    assert sleeps == [pytest.approx(1.5)]


def test_per_host_user_agent_header_and_global_override(server):
    seen: list[str] = []

    class Echo(Handler):
        def do_GET(self):  # noqa: N802
            seen.append(self.headers.get("User-Agent", ""))
            self._send(200, b"ok")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Echo)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    hosts = {"127.0.0.1": HostPolicy(min_interval_seconds=0, user_agent="HostAgent/1")}
    HttpClient(HttpPolicy(), hosts, allow_http_for_tests=True).get(url)
    HttpClient(HttpPolicy(), hosts, "Override/2", allow_http_for_tests=True).get(url)
    plain = {"127.0.0.1": HostPolicy(min_interval_seconds=0)}
    HttpClient(HttpPolicy(), plain, allow_http_for_tests=True).get(url)
    httpd.shutdown()
    assert seen[0] == "HostAgent/1" and seen[1] == "Override/2"
    assert seen[2].startswith("Python-urllib")
