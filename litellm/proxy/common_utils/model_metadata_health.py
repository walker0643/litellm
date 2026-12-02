from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias, team_may_use_deployment
from litellm.proxy.common_utils.discoverable_model_filter import is_undiscoverable_deployment

if TYPE_CHECKING:
    from litellm.router import Router
    from litellm.router_api import RouterRegistry
    from litellm.types.router import DeploymentTypedDict


@dataclass(frozen=True, slots=True)
class MetadataHealthPolicy:
    healthy_only: bool
    groups: Mapping[str, object]

    @classmethod
    def from_settings(cls, settings: Mapping[str, object]) -> MetadataHealthPolicy:
        return cls(
            settings.get("model_metadata_healthy_only") is True,
            MappingProxyType(dict(as_str_mapping(settings.get("model_group_metadata_healthy_only")) or {})),
        )

    def enabled(self, group: str) -> bool:
        value: Final = self.groups.get(group)
        return value if isinstance(value, bool) else self.healthy_only

    def needs_health(self) -> bool:
        return self.healthy_only or any(value is True for value in self.groups.values())


@dataclass(frozen=True, slots=True)
class MetadataHealth:
    policy: MetadataHealthPolicy
    healthy_ids: frozenset[str]

    @staticmethod
    async def read(
        settings: Mapping[str, object], router: Router | None, *, force: bool = False
    ) -> MetadataHealth | None:
        policy: Final = (
            MetadataHealthPolicy(True, MappingProxyType({})) if force else MetadataHealthPolicy.from_settings(settings)
        )
        if router is None or not policy.needs_health():
            return None
        return MetadataHealth(policy, await router.health().health_checks.async_get_healthy_deployment_ids())

    def eligible(self, deployment: Mapping[str, object]) -> bool:
        info: Final = as_str_mapping(deployment.get("model_info")) or {}
        deployment_id: Final = info.get("id")
        return isinstance(deployment_id, str) and deployment_id in self.healthy_ids and info.get("blocked") is not True

    def group_enabled(self, registry: RouterRegistry, name: str) -> bool:
        return self.policy.enabled(resolve_model_group_alias(registry.aliases(), name) or name)

    def deployments(
        self,
        registry: RouterRegistry,
        name: str,
        team_id: str | None,
        *,
        admin: bool,
        include_undiscoverable: bool = False,
    ) -> tuple[DeploymentTypedDict, ...] | None:
        target: Final = resolve_model_group_alias(registry.aliases(), name) or name
        if not self.policy.enabled(target):
            return None
        return tuple(
            row
            for row in registry.deployments(target, source="routed_group", team_id=team_id)
            if self._visible(row, team_id, admin=admin, include_undiscoverable=include_undiscoverable)
            and self.eligible(row)
        )

    @staticmethod
    def _visible(
        deployment: Mapping[str, object], team_id: str | None, *, admin: bool, include_undiscoverable: bool
    ) -> bool:
        info: Final = as_str_mapping(deployment.get("model_info")) or {}
        return (admin and team_id is None or team_may_use_deployment(info.get("team_id"), team_id)) and (
            admin or include_undiscoverable or not is_undiscoverable_deployment(deployment)
        )
