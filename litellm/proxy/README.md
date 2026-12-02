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


---

## Health-aware model metadata

By default, LiteLLM describes a model group using all configured deployments. Set `general_settings.model_metadata_healthy_only: true` to describe groups using only deployments with a fresh, successful background health check. To enable it for one group, leave the global setting off and set `general_settings.model_group_metadata_healthy_only.<group>: true`. A group override takes precedence in either direction. Use the configured group name for the override. Aliases inherit the policy of their target.

For example, two local servers can share the public name `active_model` even if the GPU can load only one of them at a time:

```yaml
general_settings:
  background_health_checks: true
  health_check_interval: 15
  health_check_staleness_threshold: 60
  model_group_metadata_healthy_only:
    active_model: true

model_list:
  - model_name: active_model
    litellm_params:
      model: openai/local-model-a
      api_base: http://localhost:8080/v1
      api_key: os.environ/LOCAL_MODEL_A_KEY
    model_info:
      max_input_tokens: 262144
      max_output_tokens: 32768
  - model_name: active_model
    litellm_params:
      model: hosted_vllm/local-model-b
      api_base: http://localhost:5001/v1
      api_key: os.environ/LOCAL_MODEL_B_KEY
    model_info:
      max_input_tokens: 524288
      max_output_tokens: 32768
```

If you manage deployments through the dashboard, set the same group name and deployment metadata there instead of duplicating the `model_list` in YAML. Changes in health take effect on the next discovery request after the background result is published, without restarting the proxy. Make sure your staleness threshold is longer than the time between completed checks. For multiple workers, configure the router to share health state through Redis.

`/models`, `/v1/models`, `/model_group/info`, and the public Model Hub omit opted-in groups with no eligible deployments, including during startup before the first successful check. `/models/{model_id}` and `/v1/models/{model_id}` return `404` for an unavailable group. A filtered `/model_group/info?model_group=active_model` lookup returns `{"data": []}`. Unknown, stale, unhealthy, and paused deployments cannot contribute. Existing aggregation rules still apply when several deployments qualify, so a group can advertise features that only some of them support.

`/model/info?healthy_only=true` lists just the eligible deployment rows for opted-in groups. Other groups keep the legacy group-level filter. To require fresh positive health for every returned row regardless of group policy, use `/model/info?healthy_only=true&health_filter_scope=deployment`. The explicit deployment filter also applies to `litellm_model_id` lookups and returns `{"data": []}` if the deployment is not eligible. At least one of `model_metadata_healthy_only`, an enabled group override, `model_list_healthy_only`, or `enable_health_check_routing` must be configured alongside background checks to keep the deployment health cache populated. Use `/v2/model/info` for authorized administrative inventory and `/health` to inspect probe results. Neither is filtered by the metadata policy.

This feature only changes discovery. It does not decide which deployment handles a request, alter pricing or routing rules, or probe a backend when a client asks for metadata. Configure health-based routing separately if needed.

### Folder Structure

**Routes**
- `proxy_server.py` - all openai-compatible routes - `/v1/chat/completion`, `/v1/embedding` + model info routes - `/v1/models`, `/v1/model/info`, `/v1/model_group_info` routes.
- `health_endpoints/` - `/health`, `/health/liveliness`, `/health/readiness`
- `management_endpoints/key_management_endpoints.py` - all `/key/*` routes
- `management_endpoints/team_endpoints.py` - all `/team/*` routes
- `management_endpoints/internal_user_endpoints.py` - all `/user/*` routes
- `management_endpoints/ui_sso.py` - all `/sso/*` routes
