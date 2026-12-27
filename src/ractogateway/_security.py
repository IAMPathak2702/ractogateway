"""Security helpers shared across RactoGateway.

SSRF protection
---------------
LLM agents and pipelines fetch URLs that may be chosen by a model (and so by a
prompt-injection attacker). :func:`validate_public_url` rejects URLs whose
host resolves to a non-public address (loopback, RFC1918, link-local — which
includes the cloud metadata service ``169.254.169.254`` — CGNAT, multicast,
reserved, IPv4-mapped variants, ...). :func:`safe_http_get` /
:func:`safe_http_download` re-validate **every redirect hop** and cap the
response size.

Residual risk: DNS can change between validation and connection (DNS
rebinding). For hostile environments, also enforce egress rules at the
network layer.

Set ``RACTOGATEWAY_ALLOW_PRIVATE_URLS=1`` (or pass ``allow_private=True``) to
allow private addresses, e.g. for an intranet deployment.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})
_ENV_ALLOW_PRIVATE = "RACTOGATEWAY_ALLOW_PRIVATE_URLS"


class UnsafeURLError(ValueError):
    """The URL is not allowed (bad scheme, private address, too large, ...)."""


def _private_allowed(allow_private: bool | None) -> bool:
    if allow_private is not None:
        return allow_private
    return os.environ.get(_ENV_ALLOW_PRIVATE, "").strip().lower() in {"1", "true", "yes"}


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address):
        mapped = ip.ipv4_mapped or ip.sixtofour
        if mapped is not None:
            return _is_public_ip(mapped)
        if ip.teredo is not None:
            return all(_is_public_ip(part) for part in ip.teredo)
    return ip.is_global and not (
        ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local
    )


def validate_public_url(url: str, *, allow_private: bool | None = None) -> str:
    """Return *url* if it is an http(s) URL whose host resolves to public IPs.

    Raises
    ------
    UnsafeURLError
        For non-http(s) schemes, embedded credentials, missing hosts,
        unresolvable hosts, or any resolved address that is not public.
    """
    if not isinstance(url, str) or not url.strip():
        raise UnsafeURLError("URL must be a non-empty string.")
    parts = urlsplit(url.strip())
    if parts.scheme.lower() not in _ALLOWED_SCHEMES:
        raise UnsafeURLError(f"URL scheme {parts.scheme!r} is not allowed (http/https only).")
    if parts.username or parts.password:
        raise UnsafeURLError("URLs with embedded credentials are not allowed.")
    host = parts.hostname
    if not host:
        raise UnsafeURLError("URL has no host.")
    if _private_allowed(allow_private):
        return url.strip()
    try:
        port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
    except ValueError as exc:
        raise UnsafeURLError(f"Invalid port in URL: {exc}") from exc
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as exc:
        raise UnsafeURLError(f"Cannot resolve host {host!r}.") from exc
    for info in infos:
        ip = ipaddress.ip_address(str(info[4][0]).split("%", 1)[0])
        if not _is_public_ip(ip):
            raise UnsafeURLError(
                f"Host {host!r} resolves to non-public address {ip}; refusing to fetch "
                f"(set {_ENV_ALLOW_PRIVATE}=1 to allow private networks)."
            )
    return url.strip()


def _require_httpx() -> Any:
    try:
        import httpx
    except ImportError as exc:
        raise ImportError(
            "httpx is required for URL fetching. Install with: pip install httpx"
        ) from exc
    return httpx


def _open_validated(
    client: Any, url: str, *, max_redirects: int, allow_private: bool | None
) -> Any:
    """Follow redirects manually, validating each hop. Returns an open stream response."""
    current = url
    for _ in range(max_redirects + 1):
        validate_public_url(current, allow_private=allow_private)
        request = client.build_request("GET", current)
        response = client.send(request, stream=True, follow_redirects=False)
        if response.status_code in _REDIRECT_CODES and "location" in response.headers:
            location = response.headers["location"]
            response.close()
            current = urljoin(current, location)
            continue
        return response
    raise UnsafeURLError(f"Too many redirects (> {max_redirects}).")


def safe_http_get(
    url: str,
    *,
    max_bytes: int = 2_000_000,
    timeout: float = 15.0,
    max_redirects: int = 5,
    allow_private: bool | None = None,
) -> str:
    """GET *url* as text with SSRF protection and a response-size cap."""
    httpx = _require_httpx()
    with httpx.Client(timeout=timeout) as client:
        response = _open_validated(
            client, url, max_redirects=max_redirects, allow_private=allow_private
        )
        try:
            response.raise_for_status()
            buf = bytearray()
            for chunk in response.iter_bytes():
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise UnsafeURLError(f"Response exceeds {max_bytes} bytes.")
            encoding = response.encoding or "utf-8"
            return bytes(buf).decode(encoding, errors="replace")
        finally:
            response.close()


def safe_http_download(
    url: str,
    dest: Path,
    *,
    max_bytes: int,
    timeout: float = 300.0,
    max_redirects: int = 5,
    allow_private: bool | None = None,
) -> Path:
    """Stream *url* to *dest* with SSRF protection and a size cap.

    A partially written file is removed when the cap is exceeded.
    """
    httpx = _require_httpx()
    written = 0
    try:
        with httpx.Client(timeout=timeout) as client:
            response = _open_validated(
                client, url, max_redirects=max_redirects, allow_private=allow_private
            )
            try:
                response.raise_for_status()
                declared = response.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > max_bytes:
                    raise UnsafeURLError(f"Download exceeds {max_bytes} bytes.")
                with dest.open("wb") as fh:
                    for chunk in response.iter_bytes(chunk_size=1024 * 64):
                        written += len(chunk)
                        if written > max_bytes:
                            raise UnsafeURLError(f"Download exceeds {max_bytes} bytes.")
                        fh.write(chunk)
            finally:
                response.close()
    except BaseException:  # boundary: cleaned up / converted, then re-raised
        dest.unlink(missing_ok=True)
        raise
    return dest


def iter_files_within(root: Path, pattern: str) -> list[Path]:
    """``root.glob(pattern)`` restricted to regular files that really live under *root*.

    Symlinks (or ``..`` patterns) pointing outside *root* are skipped, so a
    link such as ``upload/report.txt -> ~/.aws/credentials`` cannot be
    ingested into a RAG index and then retrieved.
    """
    base = root.resolve()
    files: list[Path] = []
    for candidate in root.glob(pattern):
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if resolved.is_file() and resolved.is_relative_to(base):
            files.append(candidate)
    return files
