"""Classify temporary service failures without treating them as scientific decisions."""
import errno
from xml.etree import ElementTree as ET


class ModelServiceError(RuntimeError):
    """The model service is temporarily unreachable; leave this target unresolved."""


def is_transient_error(exc):
    import httpx
    import requests

    current = exc
    while current is not None:
        status = getattr(current, "status_code", None) or getattr(current, "code", None)
        response = getattr(current, "response", None)
        if status is None and response is not None:
            status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status == 429 or 500 <= status < 600
        if isinstance(current, (httpx.TransportError, requests.ConnectionError,
                                requests.Timeout, requests.exceptions.ChunkedEncodingError,
                                TimeoutError, ConnectionError, ET.ParseError, ModelServiceError)):
            return True
        if isinstance(current, OSError) and current.errno in {
            errno.EAGAIN, errno.EBUSY, errno.ETIMEDOUT, errno.ECONNRESET,
            errno.ECONNREFUSED, errno.EPIPE, errno.ENETUNREACH,
        }:
            return True
        current = current.__cause__
    return False
