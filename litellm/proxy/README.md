# litellm-proxy

A local, fast, and lightweight **OpenAI-compatible server** to call 100+ LLM APIs.

## usage 

```shell 
$ uv tool install litellm
```
```shell
$ litellm --model ollama/codellama 

#INFO: Ollama running on http://0.0.0.0:8000
```

## replace openai base
```python 
import openai # openai v1.0.0+
client = openai.OpenAI(api_key="anything",base_url="http://0.0.0.0:8000") # set proxy to base_url
# request sent to model set on litellm proxy, `litellm --model`
response = client.chat.completions.create(model="gpt-3.5-turbo", messages = [
    {
        "role": "user",
        "content": "this is a test request, write a short poem"
    }
])

print(response)
``` 

[**See how to call Huggingface,Bedrock,TogetherAI,Anthropic, etc.**](https://docs.litellm.ai/docs/simple_proxy)


## Fail-closed health-aware routing

Health-aware routing defaults to `fail_open`. It can still try deployments when no recent health result is available or when every candidate is unhealthy. Set `router_settings.health_check_failure_policy: fail_closed` to require a fresh successful health check. Use `router_settings.model_group_health_policies` to override that default by `model_name`. Both settings work in YAML and in the proxy's database-backed router settings. If a key is set in YAML, the YAML value takes precedence over the database value.

For example, two local inference servers can share a GPU and serve the same model name. Only `active_model` needs to fail closed in this setup.

```yaml
model_list:
  - model_name: active_model
    litellm_params:
      model: hosted_vllm/local-model-a
      api_base: http://127.0.0.1:5001/v1
  - model_name: active_model
    litellm_params:
      model: hosted_vllm/local-model-b
      api_base: http://127.0.0.1:5002/v1

general_settings:
  background_health_checks: true
  enable_health_check_routing: true
  health_check_interval: 15
  health_check_staleness_threshold: 60

router_settings:
  health_check_failure_policy: fail_open
  model_group_health_policies:
    active_model: fail_closed
```

Before the first successful check, after a failed check, or when the last result is at least as old as `health_check_staleness_threshold`, a fail-closed deployment cannot receive inference traffic. If none can serve, the router tries configured fallbacks under their own policies. When no fallback answers, the proxy returns HTTP 503 if the requested group has no fresh healthy deployment. Requests that have not started streaming get the same HTTP error as non-streaming requests. There is no extra health probe on the request path and no `Retry-After` promise. A successful background check makes the deployment eligible again without a restart, subject to the usual routing and cooldown rules.

The policy is inactive when `enable_health_check_routing` is off. If `background_health_check_model_groups` restricts the health checks, the policy only applies to deployments in that scope. Group overrides use deployment model group names, including for aliases and deployment IDs. This setting does not change model listings or endpoint readiness. A backend can still fail between a successful check and an inference request. Retries read the latest health results and keep using the existing failure and cooldown handling.

---

### Folder Structure

**Routes**
- `proxy_server.py` - all openai-compatible routes - `/v1/chat/completion`, `/v1/embedding` + model info routes - `/v1/models`, `/v1/model/info`, `/v1/model_group_info` routes.
- `health_endpoints/` - `/health`, `/health/liveliness`, `/health/readiness`
- `management_endpoints/key_management_endpoints.py` - all `/key/*` routes
- `management_endpoints/team_endpoints.py` - all `/team/*` routes
- `management_endpoints/internal_user_endpoints.py` - all `/user/*` routes
- `management_endpoints/ui_sso.py` - all `/sso/*` routes
