import asyncio
import socket
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.proxy.health_check import build_deployment_health_states, perform_health_check
from litellm.proxy.health_check_utils.http_probe import HTTPProbe, run_http_probe


@pytest.fixture
def httpx_wire(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as wire:
        yield wire


@pytest.mark.asyncio
@pytest.mark.parametrize("status", (200, 204, 408, 429, 503))
async def test_http_status_updates_existing_deployment_health(status: int, httpx_wire: respx.MockRouter) -> None:
    health_url: Final = "http://93.184.216.34/health"
    deployment: Final = {
        "model_name": "local",
        "model_info": {"id": "deployment", "health_check_method": "http", "health_check_url": health_url},
        "litellm_params": {"model": "openai/local", "api_base": "https://inference.example/v1", "api_key": "unused"},
    }
    probe: Final = httpx_wire.get(health_url).respond(status)
    healthy, unhealthy, exceptions = await perform_health_check([deployment], max_concurrency=1)
    states: Final = build_deployment_health_states(healthy, unhealthy)
    assert {key: state["is_healthy"] for key, state in states.items()} == {"deployment": status < 300}
    assert {key: exc.status_code for key, exc in exceptions.items()} == (
        {"deployment": status} if status >= 300 else {}
    )
    assert "authorization" not in probe.calls.last.request.headers


@pytest.mark.asyncio
@pytest.mark.parametrize("url", (None, "/health", "ftp://server/health", "https://server:invalid/health"))
async def test_invalid_http_configuration_fails_without_sending_a_request(url: str | None) -> None:
    with respx.mock:
        healthy, unhealthy, _ = await perform_health_check(
            [
                {
                    "model_name": "local",
                    "model_info": {"id": "bad", "health_check_url": url},
                    "litellm_params": {"model": "openai/local"},
                }
            ],
            health_check_method="http",
        )
        assert not respx.calls
    assert healthy == []
    assert unhealthy == [
        {
            "model": "openai/local",
            "model_id": "bad",
            "error": "model_info.health_check_url must be an absolute HTTP(S) URL without credentials, query, or fragment",
        }
    ]


@pytest.mark.asyncio
async def test_http_default_allows_an_inference_override_in_the_same_group(httpx_wire: respx.MockRouter) -> None:
    health_url: Final = "http://93.184.216.34/health"
    deployments: Final = (
        {
            "model_name": "local",
            "model_info": {"id": "http", "health_check_url": health_url},
            "litellm_params": {"model": "openai/local"},
        },
        {
            "model_name": "local",
            "model_info": {"id": "inference", "health_check_method": "inference", "mode": "chat"},
            "litellm_params": {"model": "openai/local", "api_base": "https://inference.example/v1", "api_key": "test"},
        },
    )
    httpx_wire.get(health_url).respond(204)
    httpx_wire.post("https://inference.example/v1/chat/completions").respond(
        200,
        json={
            "id": "completion",
            "object": "chat.completion",
            "created": 1,
            "model": "local",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        },
    )
    healthy, unhealthy, _ = await perform_health_check(deployments, health_check_method="http")
    assert [endpoint["model_id"] for endpoint in healthy] == ["http", "inference"]
    assert unhealthy == []


@pytest.mark.asyncio
async def test_http_probe_does_not_follow_redirects_or_include_credentials_in_results(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("HEALTH_TEST_TOKEN", "synthetic-secret")
    probe: Final = HTTPProbe.from_model_info(
        {"health_check_url": "https://93.184.216.34/readiness", "health_check_bearer_token_env": "HEALTH_TEST_TOKEN"},
        "http",
    )
    assert probe is not None

    def redirect(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://93.184.216.34/readiness"
        assert request.headers["Authorization"] == "Bearer synthetic-secret"
        return httpx.Response(302, headers={"Location": "https://other.example/path?token=synthetic-secret"})

    with caplog.at_level("DEBUG", logger="litellm.proxy.health_check_utils.http_probe"):
        async with httpx.AsyncClient(transport=httpx.MockTransport(redirect), follow_redirects=True) as client:
            result: Final = await run_http_probe(probe, deployment_id="deployment", model_group="local", client=client)
    assert result["error"] == "HTTP health check returned status 302"
    assert "method=http" in caplog.text
    assert "synthetic-secret" not in f"{result!r}{caplog.text}"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ("dns", "connection", "timeout"))
async def test_probe_reports_transport_failures_without_exposing_the_destination(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def resolve(*_args: object, **_kwargs: object) -> list[tuple[int, int, int, str, tuple[str, int]]]:
        if failure == "dns":
            raise socket.gaierror("unresolved private probe address")
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", 80))]

    def fail(request: httpx.Request) -> httpx.Response:
        if failure == "timeout":
            assert request.extensions["timeout"]["read"] == 0.5
            raise httpx.ReadTimeout("private probe address", request=request)
        assert failure == "connection"
        raise httpx.ConnectError("private probe address", request=request)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    probe: Final = HTTPProbe.from_model_info(
        {"health_check_url": "http://probe.example/health", "health_check_timeout": 0.5}, "http"
    )
    assert probe is not None
    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
        result: Final = await run_http_probe(probe, deployment_id=None, model_group=None, client=client)
    assert (
        result["error"]
        == {
            "dns": "HTTP health check destination could not be resolved or is not allowed",
            "connection": "HTTP health check connection failed",
            "timeout": "HTTP health check timed out",
        }[failure]
    )
    assert "private probe address" not in repr(result)


@pytest.mark.asyncio
async def test_cancellation_reaches_the_in_flight_http_request() -> None:
    started: Final = asyncio.Event()
    cancelled: Final = asyncio.Event()
    hold: Final = asyncio.Event()

    async def wait_for_release(_request: httpx.Request) -> httpx.Response:
        started.set()
        try:
            await hold.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return httpx.Response(200)

    probe: Final = HTTPProbe.from_model_info({"health_check_url": "http://93.184.216.34/health"}, "http")
    assert probe is not None
    async with httpx.AsyncClient(transport=httpx.MockTransport(wait_for_release)) as client:
        task: Final = asyncio.create_task(run_http_probe(probe, deployment_id=None, model_group=None, client=client))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert cancelled.is_set()
