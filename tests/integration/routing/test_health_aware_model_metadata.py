from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from threading import Event
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, object_value
from integration._support.openai_wire import chat_reply
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

_GROUP: Final = "active_model"
_ROWS: Final = TypeAdapter(list[dict[str, JsonValue]])


def _backend(name: str, state: Event) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        if request.method != "POST":
            return Reply(body=b'{"object":"list","data":[]}')
        if not state.is_set():
            return Reply(status=503, body=b'{"error":{"message":"Backend is stopped"}}')
        return chat_reply(f"chatcmpl-{name}", name, name, stream=False)

    return respond


def _deployment(name: str, url: str, provider: str, limit: int) -> Mapping[str, JsonValue]:
    return {
        "model_name": _GROUP,
        "litellm_params": {"model": f"{provider}/{name}", "api_key": "local-test-key", "api_base": f"{url}/v1"},
        "model_info": {"id": name, "max_input_tokens": limit, "max_output_tokens": 32768},
    }


def _rows(proxy: Gateway, path: str) -> Sequence[Mapping[str, JsonValue]]:
    return _ROWS.validate_python(proxy.get(path)["data"])


def _ids(proxy: Gateway, path: str) -> frozenset[str]:
    return frozenset(
        str(object_value(row["model_info"])["id"]) for row in _rows(proxy, path) if row["model_name"] == _GROUP
    )


def _aggregate(proxy: Gateway) -> tuple[tuple[JsonValue, JsonValue], ...]:
    return tuple(
        (row["max_input_tokens"], row["providers"]) for row in _rows(proxy, f"/model_group/info?model_group={_GROUP}")
    )


@pytest.mark.parametrize("source", ("yaml", "database"))
def test_discovery_tracks_which_local_backend_is_loaded(gateway: Gateway, tmp_path: Path, source: str) -> None:
    left_ready: Final = Event()
    right_ready: Final = Event()
    left_ready.set()
    with wire_server(_backend("left", left_ready)) as left, wire_server(_backend("right", right_ready)) as right:
        deployments: Final = (
            _deployment("left", left.url, "openai", 262144),
            _deployment("right", right.url, "hosted_vllm", 524288),
        )
        config: Final = tmp_path / "metadata.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "general_settings": {
                        "background_health_checks": True,
                        "health_check_interval": 1,
                        "health_check_staleness_threshold": 15,
                        "model_metadata_healthy_only": True,
                        "store_model_in_db": True,
                        "proxy_config_reload_interval_seconds": 1,
                    },
                    "router_settings": {"redis_host": "os.environ/REDIS_HOST", "redis_port": "os.environ/REDIS_PORT"},
                    "model_list": list(deployments) if source == "yaml" else [],
                }
            )
        )
        with owned_proxy_process(gateway, tmp_path, {}, config=config, workers=2) as owned:
            proxy: Final = owned.gateway
            assert len(owned.worker_pids()) == 2
            if source == "database":
                for deployment in deployments:
                    proxy.post("/model/new", deployment)
            assert eventually(lambda: _ids(proxy, "/v2/model/info"), lambda ids: ids == {"left", "right"}, seconds=25)

            for name, limit, provider in (("left", 262144, "openai"), ("right", 524288, "hosted_vllm")):
                expected = ((limit, [provider]),)
                assert eventually(lambda: _aggregate(proxy), lambda rows: rows == expected, seconds=25) == expected
                assert eventually(
                    lambda: _ids(proxy, "/model/info?healthy_only=true"), lambda ids: ids == {name}, seconds=25
                ) == {name}
                assert (
                    eventually(
                        lambda: next(
                            (row.get("max_input_tokens") for row in _rows(proxy, "/v1/models") if row["id"] == _GROUP),
                            None,
                        ),
                        lambda value: value == limit,
                        seconds=25,
                    )
                    == limit
                )
                retrieved = proxy.get(f"/v1/models/{_GROUP}")
                assert (retrieved["max_input_tokens"], retrieved["owned_by"]) == (limit, provider)
                left_ready.clear()
                right_ready.set()

            right_ready.clear()
            assert eventually(lambda: _aggregate(proxy), lambda rows: not rows, seconds=25) == ()
            assert (
                eventually(
                    lambda: proxy.request("GET", f"/v1/models/{_GROUP}").status_code,
                    lambda status: status == 404,
                    seconds=25,
                )
                == 404
            )
            assert _ids(proxy, "/v2/model/info") == {"left", "right"}
