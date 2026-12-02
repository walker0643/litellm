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


## HTTP deployment health checks

LiteLLM normally checks deployments by sending inference requests. For a backend that exposes a readiness endpoint, set `model_info.health_check_method: http` to send a GET instead. For example, if llama.cpp and vLLM share one GPU:

```yaml
general_settings:
  background_health_checks: true
  health_check_interval: 15
  user_url_allowed_hosts:
    - llama-server:8080
    - vllm-server:8000

model_list:
  - model_name: active-model
    litellm_params:
      model: openai/local-llama
      api_base: http://llama-server:8080/v1
    model_info:
      health_check_method: http
      health_check_url: http://llama-server:8080/health
      health_check_timeout: 5
  - model_name: active-model
    litellm_params:
      model: hosted_vllm/local-model
      api_base: http://vllm-server:8000/v1
    model_info:
      health_check_method: http
      health_check_url: http://vllm-server:8000/health
      health_check_timeout: 5
```

To change the default for all deployments, set `general_settings.health_check_method: http`. A deployment can override it with `model_info.health_check_method: inference`. With neither setting, inference checks remain the default. A proxy admin can also enter the same `model_info` fields as JSON under **Advanced Settings > Model Info** when adding a database-backed model in the dashboard.

Use the full endpoint URL. LiteLLM does not append `/health` to `api_base`. Private endpoints need an explicit host allowlist entry. Probes do not follow redirects, read response bodies, or forward inference credentials. If the endpoint requires authentication, use HTTPS and set `model_info.health_check_bearer_token_env` to the name of an environment variable containing a dedicated bearer token.

Any 2xx response passes. Other statuses, connection errors, and timeouts fail the probe. A passing result means the health endpoint is ready. It does not promise a free inference slot. These settings apply to background checks and on-demand `GET /health` checks. The dashboard's **Test Connection** action still tests inference.

---

### Folder Structure

**Routes**
- `proxy_server.py` - all openai-compatible routes - `/v1/chat/completion`, `/v1/embedding` + model info routes - `/v1/models`, `/v1/model/info`, `/v1/model_group_info` routes.
- `health_endpoints/` - `/health`, `/health/liveliness`, `/health/readiness`
- `management_endpoints/key_management_endpoints.py` - all `/key/*` routes
- `management_endpoints/team_endpoints.py` - all `/team/*` routes
- `management_endpoints/internal_user_endpoints.py` - all `/user/*` routes
- `management_endpoints/ui_sso.py` - all `/sso/*` routes
