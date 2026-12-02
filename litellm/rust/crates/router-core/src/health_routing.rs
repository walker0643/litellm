//! Health-check-driven routing: the background health checks' results, read from the host's
//! [`RouterCache`] as Python's `DeploymentHealthCache` writes them, and
//! the filter `_async_filter_health_check_unhealthy_deployments` /
//! `_filter_health_check_unhealthy_deployments` run before the cooldown filter.

use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
    time::UNIX_EPOCH,
};

use litellm_router_types::HealthCheckFailurePolicy;

use crate::{
    cache::{HealthState, RouterCache},
    error::Error,
    health::Health,
    registry::Deployment,
    settings::Settings,
};

/// `_extract_unhealthy_ids`: the ids marked unhealthy whose result is younger than `staleness`.
pub fn unhealthy_ids(
    states: &HashMap<String, HealthState>,
    now: f64,
    staleness: f64,
) -> BTreeSet<String> {
    states
        .iter()
        .filter(|(_, state)| !state.is_healthy && now - state.timestamp < staleness)
        .map(|(id, _)| id.clone())
        .collect()
}

/// What the filter does when it would leave nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhenAllUnhealthy {
    /// The safety net: every candidate is kept.
    KeepAll,
    /// A health check probe sees no deployment.
    Nothing,
}

impl Settings {
    pub(crate) fn requires_fresh_health(&self, deployment: &Deployment) -> bool {
        self.enable_health_check_routing
            && self
                .background_health_check_model_groups
                .as_deref()
                .is_none_or(|groups| groups.contains(&deployment.model_name))
            && self
                .model_group_health_policies
                .get(&deployment.model_name)
                .copied()
                .unwrap_or(self.health_check_failure_policy)
                == HealthCheckFailurePolicy::FailClosed
    }
}

impl<C: RouterCache> Health<'_, C> {
    pub(crate) async fn health_check_filter(
        &self,
        settings: &Settings,
        deployments: Vec<Arc<Deployment>>,
        model: &str,
        fallback_hop: bool,
        fail_open: Option<WhenAllUnhealthy>,
    ) -> Result<Vec<Arc<Deployment>>, Error> {
        let scoped = settings.background_health_check_model_groups.as_deref();
        let filter_open = fail_open.filter(|_| {
            settings.enable_health_check_routing
                && (settings.allowed_fails_policy.is_none() || scoped.is_some())
                && deployments
                    .iter()
                    .any(|d| !settings.requires_fresh_health(d))
        });
        let strict = deployments
            .iter()
            .any(|d| settings.requires_fresh_health(d));
        if !strict && filter_open.is_none() {
            return Ok(deployments);
        }
        let states = self.cache().health_states().await;
        let now = self
            .now_time()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |age| age.as_secs_f64());
        let staleness = settings.health_check_staleness.as_secs_f64();
        let (mut healthy, mut unhealthy, mut stale, mut unknown) = (0, 0, 0, 0);
        let eligible: Vec<_> = deployments
            .into_iter()
            .filter(|d| {
                if !settings.requires_fresh_health(d) {
                    return true;
                }
                match states.as_ref().ok().and_then(|states| states.get(&d.id)) {
                    Some(state) if (0.0..staleness).contains(&(now - state.timestamp)) => {
                        if state.is_healthy {
                            healthy += 1;
                        } else {
                            unhealthy += 1;
                        }
                        state.is_healthy
                    }
                    Some(_) => {
                        stale += 1;
                        false
                    }
                    None => {
                        unknown += 1;
                        false
                    }
                }
            })
            .collect();
        if strict && eligible.is_empty() {
            tracing::debug!(
                model_group = model,
                policy = "fail_closed",
                healthy,
                unhealthy,
                stale,
                unknown,
                eligible = 0,
                fallback_hop,
                cache_read_failed = states.is_err(),
                "No deployments have fresh positive health checks"
            );
            return Err(Error::HealthCheckUnavailable {
                model: model.to_owned(),
            });
        }
        let (Some(when_all_unhealthy), Ok(states)) = (filter_open, states) else {
            return Ok(eligible);
        };
        let unhealthy = unhealthy_ids(&states, now, staleness);
        if unhealthy.is_empty() {
            return Ok(eligible);
        }
        let filtered: Vec<_> = eligible
            .iter()
            .filter(|d| {
                settings.requires_fresh_health(d)
                    || !unhealthy.contains(&d.id)
                    || scoped.is_some_and(|groups| !groups.contains(&d.model_name))
            })
            .cloned()
            .collect();
        if filtered.is_empty() && when_all_unhealthy == WhenAllUnhealthy::KeepAll {
            return Ok(eligible);
        }
        Ok(filtered)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::fresh_unhealthy(false, 95.0, vec!["a"])]
    #[case::stale(false, 50.0, vec![])]
    #[case::healthy(true, 95.0, vec![])]
    fn unhealthy_ids_follow_python(
        #[case] is_healthy: bool,
        #[case] timestamp: f64,
        #[case] expected: Vec<&str>,
    ) {
        let state = HealthState {
            is_healthy,
            timestamp,
        };
        let states = HashMap::from([("a".to_owned(), state)]);
        let ids = unhealthy_ids(&states, 100.0, 10.0);
        assert_eq!(ids.iter().map(String::as_str).collect::<Vec<_>>(), expected);
    }
}
