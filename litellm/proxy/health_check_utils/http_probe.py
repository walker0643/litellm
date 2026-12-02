import asyncio
import logging
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias

import httpx
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm.constants import HEALTH_CHECK_TIMEOUT_SECONDS
from litellm.litellm_core_utils.url_utils import SSRFError, validate_url
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # legacy cache accepts an untyped params dict
)

HealthCheckMethod: TypeAlias = Literal["inference", "http"]
HTTP_HEALTH_CHECK_FIELDS: Final = frozenset(
    {"health_check_method", "health_check_url", "health_check_bearer_token_env"}
)
logger: Final = logging.getLogger(__name__)


class HTTPProbeResult(TypedDict):
    health_check_response_time_ms: ReadOnly[float]
    error: NotRequired[ReadOnly[str]]
    exception: NotRequired[ReadOnly[Exception]]


@dataclass(frozen=True, slots=True, repr=False)
class HTTPProbe:
    url: httpx.URL
    timeout: float
    bearer_token_env: str | None

    @classmethod
    def from_model_info(cls, model_info: Mapping[str, object], default: HealthCheckMethod) -> "HTTPProbe | None":
        method: Final = model_info.get("health_check_method")
        if method == "inference" or (method is None and default == "inference"):
            return None
        if method is not None and method != "http":
            raise ValueError("model_info.health_check_method must be inference or http")
        url: Final = _parse_health_check_url(model_info.get("health_check_url"))
        token_env: Final = model_info.get("health_check_bearer_token_env")
        if token_env is not None and (
            not isinstance(token_env, str) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token_env) is None
        ):
            raise ValueError("model_info.health_check_bearer_token_env must be an environment variable name")
        if token_env is not None and url.scheme != "https":
            raise ValueError("Authenticated HTTP health checks require HTTPS")
        timeout: Final = model_info.get("health_check_timeout", HEALTH_CHECK_TIMEOUT_SECONDS)
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not 0 < timeout < float("inf"):
            raise ValueError("model_info.health_check_timeout must be a finite positive number of seconds")
        return cls(url, timeout, token_env)


def _parse_health_check_url(value: object) -> httpx.URL:
    message: Final = (
        "model_info.health_check_url must be an absolute HTTP(S) URL without credentials, query, or fragment"
    )
    if not isinstance(value, str) or any(char.isspace() or char in "\\?#" for char in value):
        raise ValueError(message)
    try:
        url: Final = httpx.URL(value)
    except httpx.InvalidURL:
        raise ValueError(message) from None
    if url.scheme not in {"http", "https"} or not url.host or url.userinfo:
        raise ValueError(message)
    return url


async def _probe_status(probe: HTTPProbe, client: httpx.AsyncClient) -> int:
    url, host = await asyncio.to_thread(validate_url, str(probe.url), ssl_verify=True)
    token: Final = os.getenv(probe.bearer_token_env) if probe.bearer_token_env is not None else None
    if probe.bearer_token_env is not None and not token:
        raise ValueError("HTTP health check bearer token is not configured")
    headers: Final = {"Host": host, **({"Authorization": f"Bearer {token}"} if token else {})}
    async with client.stream(
        "GET", url, headers=headers, auth=None, follow_redirects=False, timeout=probe.timeout
    ) as response:
        return response.status_code


async def run_http_probe(
    probe: HTTPProbe, *, deployment_id: str | None, model_group: str | None, client: httpx.AsyncClient | None = None
) -> HTTPProbeResult:
    start: Final = time.monotonic()
    http_client: Final = (
        client
        if client is not None
        else get_async_httpx_client(
            llm_provider="deployment_health_probe", params={"ssl_verify": True, "use_client_certificate": False}
        ).client
    )
    status_code, failure = await _probe_outcome(probe, http_client)
    duration: Final = (time.monotonic() - start) * 1000
    logger.debug(
        "deployment_health_check method=http deployment_id=%s model_group=%s duration_ms=%.2f http_status=%s failure=%s",
        deployment_id,
        model_group,
        duration,
        status_code,
        failure,
    )
    if failure is None:
        return {"health_check_response_time_ms": duration}
    return {
        "health_check_response_time_ms": duration,
        "error": failure,
        "exception": litellm.APIError(status_code=status_code or 500, message=failure, llm_provider=None, model=None),
    }


async def _probe_outcome(probe: HTTPProbe, client: httpx.AsyncClient) -> tuple[int | None, str | None]:
    try:
        code: Final = await asyncio.wait_for(_probe_status(probe, client), timeout=probe.timeout)
    except (asyncio.TimeoutError, httpx.TimeoutException):
        return 408, "HTTP health check timed out"
    except SSRFError:
        return None, "HTTP health check destination could not be resolved or is not allowed"
    except httpx.RequestError:
        return None, "HTTP health check connection failed"
    except (ValueError, TypeError):
        return None, "Invalid HTTP health check configuration"
    return code, None if 200 <= code < 300 else f"HTTP health check returned status {code}"
