"""Per-turn outbound model attempts. Never retain messages, URLs or credentials."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from ipaddress import IPv6Address, ip_address
from typing import Any

import httpx


_report: ContextVar[Callable[[int], None] | None] = ContextVar("model_request_report", default=None)
_IMAGE_COUNT = "skydive.model_image_count"


@contextmanager
def count_requests(callback: Callable[[int, int], None]) -> Iterator[None]:
    """Report running (requests, images) totals shared by tasks spawned in this scope."""
    requests = images = 0

    def report(sent_images: int) -> None:
        nonlocal requests, images
        requests += 1
        images += sent_images
        try:
            callback(requests, images)
        except Exception:
            # Diagnostics must not interrupt inference or log callback details.
            pass

    token = _report.set(report)
    try:
        yield
    finally:
        _report.reset(token)


def model_extensions(messages: list[dict[str, Any]]) -> dict[str, int]:
    """Mark only inference POSTs, using HTTPX-local metadata, not HTTP headers."""
    if _report.get() is None:
        return {}
    images = 0
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            if isinstance(url, str) and url and not url.startswith("cache://"):
                images += 1
    return {_IMAGE_COUNT: images}


def _is_local(host: str) -> bool:
    host = host.rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ip_address(host)
    except ValueError:
        return False
    if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback or address.is_unspecified


async def on_model_request(request: httpx.Request) -> None:
    """HTTPX runs this after serialization and before each transport attempt."""
    report = _report.get()
    images = request.extensions.get(_IMAGE_COUNT)
    if report is None or images is None or request.method != "POST":
        return
    host = request.url.raw_host.decode("ascii")
    if request.url.scheme in ("http", "https") and host and not _is_local(host):
        report(images)
