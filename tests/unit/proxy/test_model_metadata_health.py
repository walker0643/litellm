import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import pytest
import respx
from fastapi import HTTPException

from litellm import Router
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.redis.stores.deployment_health import DeploymentHealthStates
from litellm.router_utils import health_state_cache

_NOW: Final = 1_800_000_000.0
_ADMIN: Final = UserAPIKeyAuth(api_key="sk-test", user_role=LitellmUserRoles.PROXY_ADMIN)


def _row(
    deployment_id: str, model: str, limit: int, info: Mapping[str, object] = MappingProxyType({})
) -> Mapping[str, object]:
    return {
        "model_name": "active_model",
        "litellm_params": {"model": model, "api_key": "sk-local", "rpm": limit // 100},
        "model_info": {
            "id": deployment_id,
            "max_input_tokens": limit,
            "max_output_tokens": limit // 2,
            "input_cost_per_token": limit / 100_000,
            "output_cost_per_token": limit / 50_000,
            "mode": "chat",
            "custom_tags": [deployment_id],
            "display_name": deployment_id,
            **info,
        },
    }


@pytest.fixture
def metadata_router(monkeypatch: pytest.MonkeyPatch, local_model_cost_map: object) -> Router:
    router: Final = Router(
        model_list=[
            _row("small", "openai/small-local", 1000),
            _row(
                "large",
                "hosted_vllm/large-local",
                4000,
                {
                    "supports_reasoning": True,
                    "supports_function_calling": True,
                    "supports_parallel_function_calling": True,
                    "supports_vision": True,
                    "supports_web_search": True,
                    "reasoning_effort_levels": ["low", "high"],
                    "supported_endpoints": ["/v1/responses"],
                },
            ),
            _row("hidden", "openai/hidden-local", 8000, {"discoverable": False}),
            _row("foreign", "openai/foreign-local", 16000, {"team_id": "other"}),
        ],
        model_group_alias={"stable": "active_model"},
        health_check_staleness_threshold=60,
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.registry().all())
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(health_state_cache.time, "time", lambda: _NOW)
    return router


def _health(router: Router, values: Mapping[str, tuple[bool, float]]) -> None:
    states: Final[DeploymentHealthStates] = {
        model_id: {"is_healthy": healthy, "timestamp": _NOW - age, "reason": ""}
        for model_id, (healthy, age) in values.items()
    }
    router.health().health_checks.set_deployment_health_states(states)


@pytest.mark.asyncio
async def test_health_switch_updates_discovery_and_preserves_inventory(
    metadata_router: Router, monkeypatch: pytest.MonkeyPatch
):
    router: Final = metadata_router
    original: Final = tuple(row["model_info"].copy() for row in router.registry().all())
    admin: Final = _ADMIN
    monkeypatch.setattr(proxy_server.litellm, "public_model_groups", ["stable"])
    _health(router, {"small": (True, 0), "large": (False, 0), "hidden": (True, 60)})
    baseline: Final = (await proxy_server.model_group_info(admin, "active_model"))["data"][0]
    assert baseline.max_input_tokens > 4000
    legacy: Final = await proxy_server.model_info_v1(admin, healthy_only=True)
    assert {row["model_info"]["id"] for row in json.loads(legacy.body)["data"]} == {
        "small",
        "large",
        "hidden",
        "foreign",
    }

    monkeypatch.setattr(proxy_server, "general_settings", {"model_metadata_healthy_only": True})
    for deployment_id, limit, provider, capability in (
        ("small", 1000, "openai", False),
        ("large", 4000, "hosted_vllm", True),
    ):
        _health(router, {"small": (not capability, 0), "large": (capability, 0)})
        (group,) = (await proxy_server.model_group_info(admin, "stable"))["data"]
        assert group.model_group == "stable" and group.is_public_model_group is True
        assert group.providers == [provider]
        assert (group.max_input_tokens, group.max_output_tokens, group.rpm) == (limit, limit // 2, limit // 100)
        assert group.input_cost_per_token == pytest.approx(limit / 100_000)
        (price,) = group.deployment_pricing
        assert price.provider == provider
        assert price.costs["input_cost_per_token"] == pytest.approx(limit / 100_000)
        assert group.custom_tags == (deployment_id,)
        assert group.supports_reasoning is capability
        assert group.supports_function_calling is capability
        assert group.supports_parallel_function_calling is capability
        assert group.supports_vision is capability
        assert group.supports_web_search is capability
        assert ("/v1/responses" in (group.supported_endpoints or ())) is capability
        assert ("high" in (group.supported_reasoning_efforts or ())) is capability
        listing: Final = await proxy_server.model_list(user_api_key_dict=admin)
        assert {row["id"]: row["max_input_tokens"] for row in listing["data"]} == {
            "active_model": limit,
            "stable": limit,
        }
        single: Final = await proxy_server.model_info("stable", admin)
        assert (single["id"], single["owned_by"], single["max_input_tokens"]) == ("stable", provider, limit)
        filtered: Final = await proxy_server.model_info_v1(admin, healthy_only=True)
        assert {row["model_info"]["id"] for row in json.loads(filtered.body)["data"]} == {deployment_id}
        catalog: Final = await proxy_server.codex_catalog_rows_for_key(admin)
        assert {item.display_name for item in catalog} == {deployment_id}
        assert {item.configured_max_input_tokens for item in catalog} == {(limit,)}

    _health(router, {"small": (True, 60), "large": (False, 0)})
    assert (await proxy_server.model_group_info(admin, "stable"))["data"] == []
    assert (await proxy_server.model_list(user_api_key_dict=admin))["data"] == []
    with pytest.raises(HTTPException) as error:
        await proxy_server.model_info("stable", admin)
    assert error.value.status_code == 404
    inventory: Final = await proxy_server.model_info_v1(admin)
    assert {row["model_info"]["id"] for row in json.loads(inventory.body)["data"]} == {
        "small",
        "large",
        "hidden",
        "foreign",
    }
    lookup: Final = await proxy_server.model_info_v1(admin, litellm_model_id="large", healthy_only=True)
    assert json.loads(lookup.body)["data"][0]["model_info"]["id"] == "large"
    assert tuple(row["model_info"] for row in router.registry().all()) == original


@pytest.mark.asyncio
async def test_group_policy_uses_only_visible_deployments_and_keeps_legacy_aggregation(
    metadata_router: Router, monkeypatch: pytest.MonkeyPatch
):
    caller: Final = UserAPIKeyAuth(
        api_key="sk-test", user_role=LitellmUserRoles.INTERNAL_USER, team_id="ours", models=["active_model"]
    )
    monkeypatch.setattr(proxy_server, "general_settings", {"model_group_metadata_healthy_only": {"active_model": True}})
    _health(metadata_router, dict.fromkeys(("small", "large", "hidden", "foreign"), (True, 0)))
    (group,) = (await proxy_server.model_group_info(caller))["data"]
    assert group.max_input_tokens == 4000
    assert group.rpm == 50
    assert set(group.providers) == {"openai", "hosted_vllm"}
    assert set(group.custom_tags) == {"small", "large"}

    _health(metadata_router, {"small": (False, 0), "large": (False, 0)})
    assert (await proxy_server.model_group_info(caller))["data"] == []
    assert (await proxy_server.model_list(user_api_key_dict=caller))["data"] == []
    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {"model_metadata_healthy_only": True, "model_group_metadata_healthy_only": {"active_model": False}},
    )
    assert (await proxy_server.model_group_info(caller, "active_model"))["data"]


@pytest.mark.asyncio
async def test_explicit_deployment_filter_does_not_require_enabling_metadata(
    metadata_router: Router, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(proxy_server, "general_settings", {"model_list_healthy_only": True})
    proxy_server._write_health_state_to_router_cache([{"model_id": "small"}], [{"model_id": "large"}])
    filtered: Final = await proxy_server.model_info_v1(_ADMIN, healthy_only=True, health_filter_scope="deployment")
    assert {row["model_info"]["id"] for row in json.loads(filtered.body)["data"]} == {"small"}
    unhealthy: Final = await proxy_server.model_info_v1(
        _ADMIN, litellm_model_id="large", healthy_only=True, health_filter_scope="deployment"
    )
    assert json.loads(unhealthy.body)["data"] == []


@pytest.mark.asyncio
async def test_discovery_does_not_probe_or_inherit_capabilities_from_an_unhealthy_sibling(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: object
) -> None:
    model: Final = "ollama/health-metadata-test"
    router: Final = Router(
        model_list=[
            _row("small", model, 1000),
            _row("large", model, 4000, {"supports_reasoning": True, "supports_vision": True}),
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.registry().all())
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "general_settings", {"model_metadata_healthy_only": True})
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(health_state_cache.time, "time", lambda: _NOW)
    _health(router, {"small": (True, 0), "large": (False, 0)})

    with respx.mock(assert_all_called=False) as outbound:
        probe: Final = outbound.post(url__regex=r".*/api/show").respond(json={})
        (group,) = (await proxy_server.model_group_info(_ADMIN))["data"]
        assert group.max_input_tokens == 1000
        assert not group.supports_reasoning and not group.supports_vision
        assert (await proxy_server.model_list(user_api_key_dict=_ADMIN))["data"][0]["max_input_tokens"] == 1000
        await proxy_server.model_info_v1(_ADMIN, healthy_only=True)
        await proxy_server.codex_catalog_rows_for_key(_ADMIN)
        assert not probe.called
