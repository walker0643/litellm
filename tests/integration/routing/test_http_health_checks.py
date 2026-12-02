from pathlib import Path
from threading import Event
from typing import Final
from urllib.parse import urlsplit

import pytest
import yaml
from integration._support.client import Gateway, eventually
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue


@pytest.mark.parametrize("source", ("yaml", "database"))
def test_http_health_checks_report_deployment_transitions_without_inference(
    gateway: Gateway, tmp_path: Path, source: str
) -> None:
    unavailable: Final = Event()

    def respond(request: Request) -> Reply:
        if (request.method, request.target) != ("GET", "/health"):
            return Reply(status=503)
        return Reply(status=503 if unavailable.is_set() else 204, body=b"")

    with wire_server(respond) as wire:
        group: Final = "active-model"
        info: Final[dict[str, JsonValue]] = {
            "id": "http-health-deployment",
            "health_check_method": "http",
            "health_check_url": f"{wire.url}/health",
            "health_check_timeout": 2,
        }
        config: Final = tmp_path / "health.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "general_settings": {
                        "background_health_checks": True,
                        "health_check_interval": 1,
                        "store_model_in_db": True,
                        "user_url_allowed_hosts": [urlsplit(wire.url).netloc],
                    },
                    "model_list": [
                        {
                            "model_name": group,
                            "litellm_params": {
                                "model": "openai/local",
                                "api_base": f"{wire.url}/v1",
                                "api_key": "inference-only-test-key",
                            },
                            "model_info": info,
                        }
                    ]
                    if source == "yaml"
                    else [],
                }
            )
        )
        with owned_proxy(gateway, tmp_path, {}, config=config) as proxy, proxy.scenario() as scenario:
            if source == "database":
                scenario.model(
                    name=group,
                    model_info=info,
                    model="openai/local",
                    api_base=f"{wire.url}/v1",
                    api_key="inference-only-test-key",
                )

            def status() -> int:
                return proxy.request("GET", "/health", params={"model_id": "http-health-deployment"}).status_code

            assert eventually(status, lambda code: code == 200, seconds=15) == 200
            unavailable.set()
            assert eventually(status, lambda code: code == 503, seconds=15) == 503
            unavailable.clear()
            assert eventually(status, lambda code: code == 200, seconds=15) == 200
            requests: Final = wire.drain()
    probes: Final = tuple(request for request in requests if (request.method, request.target) != ("GET", "/v1/models"))
    assert len(probes) >= 3
    assert {(request.method, request.target, request.headers.get("authorization")) for request in probes} == {
        ("GET", "/health", None)
    }
