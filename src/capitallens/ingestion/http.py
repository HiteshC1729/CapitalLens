"""Small, safe HTTP client built on the standard library.

Safety properties:
- only https URLs on an explicit host allowlist (also enforced on every redirect)
- per-host minimum interval between requests (respects robots.txt crawl delays)
- timeout, bounded retries with exponential backoff for transient failures
- response size cap, so a wrong URL cannot fill the disk
Response bodies are returned as bytes and are never executed or interpreted here.
"""

from __future__ import annotations

import logging
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlparse

from capitallens.config.sources import HostPolicy, HttpPolicy

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    """The request failed permanently or exhausted its retries."""


class BlockedUrlError(FetchError):
    """The URL violates the allowlist or scheme policy."""


@dataclass(frozen=True)
class FetchResult:
    url: str
    final_url: str
    status: int
    content_type: str | None
    body: bytes


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, check: Callable[[str], None]) -> None:
        self._check = check

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        self._check(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class HttpClient:
    def __init__(
        self,
        policy: HttpPolicy,
        hosts: dict[str, HostPolicy],
        user_agent: str | None = None,
        *,
        allow_http_for_tests: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._policy = policy
        self._hosts = hosts
        self._user_agent = user_agent
        self._allow_http = allow_http_for_tests
        self._sleep = sleep
        self._clock = clock
        self._last_request: dict[str, float] = {}
        self._opener = urllib.request.build_opener(_CheckedRedirect(self._check_url))

    # ----- policy -----
    def _check_url(self, url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme != "https" and not (self._allow_http and parsed.scheme == "http"):
            raise BlockedUrlError(f"blocked non-https URL: {url}")
        if parsed.hostname not in self._hosts:
            raise BlockedUrlError(f"host not in allowlist: {parsed.hostname}")

    def _throttle(self, host: str) -> None:
        wait = self._hosts[host].min_interval_seconds
        last = self._last_request.get(host)
        if last is not None:
            remaining = wait - (self._clock() - last)
            if remaining > 0:
                self._sleep(remaining)
        self._last_request[host] = self._clock()

    # ----- public API -----
    def get(self, url: str, *, max_bytes: int | None = None) -> FetchResult:
        return self._request(url, None, None, max_bytes)

    def post_form(self, url: str, body: bytes, *, max_bytes: int | None = None) -> FetchResult:
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        return self._request(url, body, headers, max_bytes)

    # ----- internals -----
    def _request(
        self,
        url: str,
        data: bytes | None,
        headers: dict[str, str] | None,
        max_bytes: int | None,
    ) -> FetchResult:
        self._check_url(url)
        host = urlparse(url).hostname or ""
        limit = max_bytes or self._policy.max_bytes
        last_error: Exception | None = None
        attempts = self._policy.max_retries + 1
        for attempt in range(1, attempts + 1):
            self._throttle(host)
            try:
                return self._once(url, data, headers, limit)
            except BlockedUrlError:
                raise
            except urllib.error.HTTPError as exc:
                if exc.code not in RETRYABLE_STATUS:
                    raise FetchError(f"HTTP {exc.code} for {url}") from exc
                last_error = exc
                retry_after = _parse_retry_after(exc.headers.get("Retry-After"))
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_error = exc
                retry_after = None
            if attempt == attempts:
                break
            delay = min(
                self._policy.backoff_max_seconds,
                retry_after
                if retry_after is not None
                else self._policy.backoff_base_seconds * 2 ** (attempt - 1),
            )
            log.warning(
                "request failed (%s), retry %d/%d in %.1fs: %s",
                last_error,
                attempt,
                attempts - 1,
                delay,
                url,
            )
            self._sleep(delay)
        raise FetchError(f"giving up after {attempts} attempts: {url}: {last_error}")

    def _once(
        self, url: str, data: bytes | None, headers: dict[str, str] | None, limit: int
    ) -> FetchResult:
        req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
        for key, value in (headers or {}).items():
            req.add_header(key, value)
        agent = self._user_agent or self._hosts[urlparse(url).hostname or ""].user_agent
        if agent:
            req.add_header("User-Agent", agent)
        with self._opener.open(req, timeout=self._policy.timeout_seconds) as resp:
            declared = resp.headers.get("Content-Length")
            if declared and declared.isdigit() and int(declared) > limit:
                raise FetchError(f"Content-Length {declared} exceeds limit {limit}: {url}")
            body = resp.read(limit + 1)
            if len(body) > limit:
                raise FetchError(f"response exceeds size limit {limit} bytes: {url}")
            return FetchResult(
                url=url,
                final_url=resp.geturl(),
                status=resp.status,
                content_type=resp.headers.get("Content-Type"),
                body=body,
            )


def _parse_retry_after(value: str | None) -> float | None:
    if value and value.strip().isdigit():
        return float(value.strip())
    return None
