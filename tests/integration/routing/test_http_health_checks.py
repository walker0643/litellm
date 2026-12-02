from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from ssl import PROTOCOL_TLS_SERVER, SSLContext
from threading import Event
from typing import Final
from urllib.parse import urlsplit

import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, eventually, list_value, object_value
from integration._support.openai_wire import answering_model_discovery, chat_reply
from integration._support.process import owned_proxy, self_signed_certificate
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


def test_http_health_results_control_routing_while_a_request_is_in_flight(gateway: Gateway, tmp_path: Path) -> None:
    busy: Final = Event()
    release_inference: Final = Event()
    stall_probe: Final = Event()
    release_probe: Final = Event()
    primary_ready: Final = Event()
    primary_ready.set()

    def respond(request: Request) -> Reply:
        if (request.method, request.target) == ("GET", "/primary/health"):
            if stall_probe.is_set():
                release_probe.wait(timeout=30)
            return Reply(status=204 if primary_ready.is_set() else 503, body=b"")
        if (request.method, request.target) == ("GET", "/backup/health"):
            return Reply(status=204, body=b"")
        if request.method == "GET" and request.target.endswith("/v1/models"):
            return Reply(body=b'{"object":"list","data":[]}')
        body: Final = JSON_OBJECT.validate_json(request.body)
        messages: Final = list_value(body["messages"])
        if any(object_value(message).get("content") == "hold the inference slot" for message in messages):
            busy.set()
            release_inference.wait(timeout=30)
        served: Final = "primary" if request.target == "/primary/v1/chat/completions" else "backup"
        return chat_reply(f"chatcmpl-{served}", "local", served, stream=False)

    with wire_server(respond) as wire:
        config: Final = tmp_path / "routing-health.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "general_settings": {
                        "background_health_checks": True,
                        "enable_health_check_routing": True,
                        "health_check_interval": 1,
                        "user_url_allowed_hosts": [urlsplit(wire.url).netloc],
                    },
                    "router_settings": {"num_retries": 0, "disable_cooldowns": True},
                    "model_list": [
                        {
                            "model_name": "active-model",
                            "litellm_params": {
                                "model": "openai/local",
                                "api_base": f"{wire.url}/{name}/v1",
                                "api_key": "inference-only-test-key",
                                "order": order,
                            },
                            "model_info": {
                                "id": name,
                                "health_check_method": "http",
                                "health_check_url": f"{wire.url}/{name}/health",
                                "health_check_timeout": 0.5,
                            },
                        }
                        for order, name in enumerate(("primary", "backup"), start=1)
                    ],
                }
            )
        )
        with owned_proxy(gateway, tmp_path, {}, config=config) as proxy, ThreadPoolExecutor(max_workers=1) as pool:

            def primary_health() -> tuple[int, str | None]:
                response: Final = proxy.request("GET", "/health", params={"model_id": "primary"})
                unhealthy: Final = list_value(JSON_OBJECT.validate_json(response.content)["unhealthy_endpoints"])
                error: Final = object_value(unhealthy[0]).get("error") if unhealthy else None
                return response.status_code, error if isinstance(error, str) else None

            def served_by(text: str) -> JsonValue:
                return proxy.chat("active-model", text=text)["id"]

            assert eventually(primary_health, lambda result: result[0] == 200, seconds=12) == (200, None)
            held: Final = pool.submit(served_by, "hold the inference slot")
            try:
                assert busy.wait(timeout=5), "The primary did not receive the inference request"
                primary_ready.clear()
                failure: Final = (503, "HTTP health check returned status 503")
                assert eventually(primary_health, lambda result: result == failure, seconds=8) == failure
                failed_routes: Final = tuple(served_by("route around the unhealthy primary") for _ in range(3))
                assert failed_routes == ("chatcmpl-backup",) * 3
                primary_ready.set()
                assert eventually(primary_health, lambda result: result[0] == 200, seconds=8) == (200, None)
                assert not held.done(), "The primary recovered only after the held inference request finished"
            finally:
                release_inference.set()
            assert held.result(timeout=5) == "chatcmpl-primary"
            assert served_by("route to the recovered primary") == "chatcmpl-primary"

            stall_probe.set()
            try:
                timeout_result: Final = (503, "HTTP health check timed out")
                assert eventually(primary_health, lambda result: result == timeout_result, seconds=8) == timeout_result
                assert served_by("route around the timed out primary") == "chatcmpl-backup"
            finally:
                release_probe.set()
                stall_probe.clear()
        inference_targets: Final = tuple(request.target for request in wire.drain() if request.method == "POST")
    assert inference_targets == (
        "/primary/v1/chat/completions",
        *("/backup/v1/chat/completions",) * 3,
        "/primary/v1/chat/completions",
        "/backup/v1/chat/completions",
    )


def test_https_health_probes_require_a_trusted_certificate_before_sending_a_token(
    gateway: Gateway, tmp_path: Path
) -> None:
    trusted_certificate: Final = self_signed_certificate(tmp_path)
    other_certificate: Final = self_signed_certificate(tmp_path)
    trusted_tls: Final = SSLContext(PROTOCOL_TLS_SERVER)
    trusted_tls.load_cert_chain(trusted_certificate.certificate, trusted_certificate.key)
    other_tls: Final = SSLContext(PROTOCOL_TLS_SERVER)
    other_tls.load_cert_chain(other_certificate.certificate, other_certificate.key)
    token: Final = "synthetic-health-token"

    def respond(request: Request) -> Reply:
        if (request.method, request.target) != ("GET", "/health"):
            return Reply(status=404)
        return Reply(status=204 if request.headers.get("authorization") == f"Bearer {token}" else 401, body=b"")

    with (
        wire_server(answering_model_discovery(respond), tls=trusted_tls) as trusted,
        wire_server(answering_model_discovery(respond), tls=other_tls) as untrusted,
    ):
        config: Final = tmp_path / "tls-health.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "general_settings": {
                        "health_check_method": "http",
                        "user_url_allowed_hosts": [urlsplit(wire.url).netloc for wire in (trusted, untrusted)],
                    },
                    "model_list": [
                        {
                            "model_name": name,
                            "litellm_params": {
                                "model": "openai/local",
                                "api_base": f"{gateway.upstream_url}/v1",
                                "api_key": "synthetic-inference-token",
                            },
                            "model_info": {
                                "id": name,
                                "health_check_url": f"{wire.url}/health",
                                "health_check_bearer_token_env": "PROBE_TEST_TOKEN",
                            },
                        }
                        for name, wire in (("trusted", trusted), ("untrusted", untrusted))
                    ],
                }
            )
        )
        with owned_proxy(
            gateway,
            tmp_path,
            {"SSL_CERT_FILE": str(trusted_certificate.certificate), "SSL_VERIFY": "False", "PROBE_TEST_TOKEN": token},
            config=config,
        ) as proxy:
            accepted: Final = proxy.request("GET", "/health", params={"model_id": "trusted"})
            refused: Final = proxy.request("GET", "/health", params={"model_id": "untrusted"})
            assert (accepted.status_code, refused.status_code) == (200, 503)
            assert "HTTP health check connection failed" in refused.text
        assert tuple(
            (request.method, request.target, request.headers.get("authorization")) for request in trusted.drain()
        ) == (("GET", "/health", f"Bearer {token}"),)
        assert untrusted.drain() == ()
