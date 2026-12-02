from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, eventually, object_value
from integration._support.openai_wire import chat_reply
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

_PROMPT: Final = "Which local backend is loaded?"


def _backend(name: str, healthy: Event, initial_probe: Event) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        if request.method != "POST":
            return Reply(body=b'{"object":"list","data":[]}')
        body: Final = JSON_OBJECT.validate_json(request.body)
        if _PROMPT.encode() not in request.body and not initial_probe.wait(25):
            return Reply(status=500)
        if _PROMPT.encode() not in request.body and not healthy.is_set():
            return Reply(status=503, body=b'{"error":{"message":"Backend is stopped"}}')
        return chat_reply(f"chatcmpl-{name}", name, name, stream=body.get("stream") is True)

    return respond


def _chat(proxy: Gateway, *, stream: bool = False) -> httpx.Response:
    return proxy.request(
        "POST",
        "/v1/chat/completions",
        {"model": "active_model", "messages": [{"role": "user", "content": _PROMPT}], "stream": stream},
    )


def _assert_unavailable(response: httpx.Response) -> None:
    assert response.status_code == 503, response.text
    assert response.headers["content-type"].startswith("application/json"), response.headers
    error: Final = object_value(JSON_OBJECT.validate_json(response.content)["error"])
    assert (error["code"], error["type"], error["param"]) == ("503", "service_unavailable", None)
    assert "active_model" in str(error["message"])
    assert "127.0.0.1" not in str(error["message"])


@pytest.mark.parametrize("source", ("yaml", "database"))
def test_fail_closed_router_tracks_model_switches_without_probing_on_the_request_path(
    gateway: Gateway, tmp_path: Path, source: str
) -> None:
    left_live: Final = Event()
    right_live: Final = Event()
    allow_probes: Final = Event()
    settings: Final[Mapping[str, JsonValue]] = {"model_group_health_policies": {"active_model": "fail_closed"}}
    with (
        wire_server(_backend("left", left_live, allow_probes)) as left,
        wire_server(_backend("right", right_live, allow_probes)) as right,
    ):
        path: Final = tmp_path / "health-policy.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "general_settings": {
                        "background_health_checks": True,
                        "enable_health_check_routing": True,
                        "health_check_interval": 1,
                        "health_check_staleness_threshold": 30,
                        "proxy_config_reload_interval_seconds": 1,
                        "store_model_in_db": True,
                    },
                    "router_settings": {
                        "num_retries": 2,
                        "cooldown_time": 0,
                        "routing_strategy": "least-busy",
                        **(settings if source == "yaml" else {}),
                    },
                    "model_list": [
                        {
                            "model_name": "active_model",
                            "litellm_params": {
                                "model": "openai/local",
                                "api_key": "local-test-key",
                                "api_base": f"{base}/v1",
                            },
                            "model_info": {"id": name},
                        }
                        for name, base in (("left", left.url), ("right", right.url))
                    ],
                }
            )
        )
        try:
            with owned_proxy(gateway, tmp_path, {}, config=path) as proxy:
                if source == "database":
                    allowed: Final = _chat(proxy)
                    assert allowed.status_code == 200, allowed.text
                    left.drain()
                    right.drain()
                    proxy.post("/config/update", {"router_settings": dict(settings)})
                    _assert_unavailable(
                        eventually(lambda: _chat(proxy), lambda answer: answer.status_code == 503, seconds=15)
                    )
                    left.drain()
                    right.drain()

                _assert_unavailable(_chat(proxy))
                assert not any(_PROMPT.encode() in request.body for request in (*left.drain(), *right.drain()))

                left_live.set()
                allow_probes.set()

                def wait_for(healthy: int, unhealthy: int) -> None:
                    def counts() -> tuple[object, object]:
                        response: Final = proxy.request("GET", "/health")
                        body: Final = JSON_OBJECT.validate_json(response.content)
                        return body.get("healthy_count"), body.get("unhealthy_count")

                    assert eventually(counts, lambda seen: seen == (healthy, unhealthy), seconds=25) == (
                        healthy,
                        unhealthy,
                    )

                wait_for(1, 1)
                first: Final = _chat(proxy)
                assert first.status_code == 200 and '"content":"left"' in first.text.replace(" ", ""), first.text

                left_live.clear()
                wait_for(0, 2)
                _assert_unavailable(_chat(proxy, stream=True))
                _assert_unavailable(_chat(proxy))

                right_live.set()
                wait_for(1, 1)
                with ThreadPoolExecutor(max_workers=4) as executor:
                    pending: Final = tuple(executor.submit(_chat, proxy, stream=True) for _ in range(4))
                    recovered: Final = tuple(answer.result() for answer in pending)
                assert {response.status_code for response in recovered} == {200}
                assert all('"content":"right"' in response.text.replace(" ", "") for response in recovered)
                assert sum(_PROMPT.encode() in request.body for request in left.drain()) == 1
                assert sum(_PROMPT.encode() in request.body for request in right.drain()) == len(recovered)
        finally:
            allow_probes.set()
