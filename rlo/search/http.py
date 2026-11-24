"""One HTTPS POST per call. No retries, no redirects, fixed error text that never echoes credentials."""
from __future__ import annotations

import json
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


class TransportError(RuntimeError):
    """Fixed, credential-free failure category; `code` is what gets counted and shown to the model."""

    def __init__(self, code, *, http_status=None, latency_s=None, body=None):
        super().__init__(code)
        self.code = code
        self.http_status = http_status
        self.latency_s = latency_s
        self.body = body  # raw error body bytes (logged privately, never shown to the model)


@dataclass
class HttpResponse:
    status: int
    body: bytes
    latency_s: float
    headers: dict


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


KEEP_HEADERS = ("content-type", "x-request-id", "request-id", "retry-after", "x-ratelimit-limit",
                "x-ratelimit-remaining", "x-ratelimit-reset", "x-ratelimit-used")


class HttpsJsonTransport:
    """POST JSON once. Any non-200 status, timeout or connection failure raises TransportError."""

    def __init__(self, *, timeout_s=30.0, max_response_bytes=4_000_000, ca_file=None, clock=time.monotonic):
        self.timeout_s = float(timeout_s)
        self.max_response_bytes = int(max_response_bytes)
        context = ssl.create_default_context(cafile=ca_file)
        self._opener = urllib.request.build_opener(_NoRedirect(), urllib.request.HTTPSHandler(context=context))
        self._clock = clock

    def post_json(self, url, headers, body):
        if not url.startswith("https://"):
            raise TransportError("non_https_endpoint")
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=data, method="POST",
                                         headers={"Content-Type": "application/json", "Accept": "application/json",
                                                  **headers})
        started = self._clock()
        try:
            with self._opener.open(request, timeout=self.timeout_s) as response:
                raw = response.read(self.max_response_bytes + 1)
                status = response.status
                kept = {k: v for k, v in response.headers.items() if k.lower() in KEEP_HEADERS}
        except urllib.error.HTTPError as exc:
            latency = self._clock() - started
            try:
                err_body = exc.read(65_536)
            except Exception:  # noqa: BLE001 - the error body is optional diagnostics
                err_body = b""
            raise TransportError(f"http_{exc.code}", http_status=exc.code, latency_s=latency, body=err_body) from None
        except TimeoutError:
            raise TransportError("timeout", latency_s=self._clock() - started) from None
        except urllib.error.URLError as exc:
            code = "timeout" if isinstance(exc.reason, TimeoutError) else "connection_error"
            raise TransportError(code, latency_s=self._clock() - started) from None
        except (ConnectionError, ssl.SSLError, OSError):
            raise TransportError("connection_error", latency_s=self._clock() - started) from None
        latency = self._clock() - started
        if status != 200:
            raise TransportError(f"http_{status}", http_status=status, latency_s=latency, body=raw[:65_536])
        if len(raw) > self.max_response_bytes:
            raise TransportError("response_too_large", http_status=status, latency_s=latency)
        return HttpResponse(status=status, body=raw, latency_s=latency, headers=kept)
