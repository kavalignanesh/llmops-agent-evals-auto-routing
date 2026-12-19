# LLMOps, Agent Evals, and Auto-Routing

A small AI gateway that routes requests between a lower-cost model and a stronger model. It includes an OpenAI-compatible provider adapter, retries and fallback, and SQLite usage telemetry.

## First milestone

- `POST /v1/chat` accepts a list of chat messages and routes them using visible complexity rules.
- The default providers are deterministic mocks, so the project works without an API key.
- An OpenAI-compatible provider can be enabled with a local `.env` file.
- Failed calls are retried and then sent to the other model tier as a fallback.
- Successful replies are cached in memory for five minutes by default.
- Every request logs its model, route and reason, token counts, estimated cost, latency, retry count, fallback status, and error type.
- `GET /v1/usage` reports aggregate request and usage totals.
- The request log intentionally stores no prompt or response text. Cache entries are in-memory only; cache hits record zero new token usage and cost.
- Provider failures return HTTP 502 and still create an error log row.

The mock's token counts use a simple character estimate and its rates are illustrative. The `.env.example` starter uses OpenAI's `gpt-6-luna` for the cheaper tier and `gpt-6.2-sol` for the stronger tier. Add your API key to the local `.env` file before making live requests; never commit `.env` or put a key in source code. The configured rates are starting estimates and should be checked against the [current OpenAI pricing](https://developers.openai.com/api/docs/pricing).

## Run in a Python terminal

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python main.py
```

The API listens at `http://127.0.0.1:8000`. Open the root URL for a local chat and usage dashboard, or `http://127.0.0.1:8000/docs` for the interactive API page. With an empty API key, the app uses mock models and makes no paid provider calls.

## Run with Docker

```powershell
docker build -t ai-gateway .
docker run --rm -p 8000:8000 -v ai-gateway-data:/app/data ai-gateway
```

The container uses mock models by default. For a live provider, add `--env-file .env` to `docker run`; the database is kept in the named volume.

Example request from PowerShell:

```powershell
$body = @{ messages = @(@{ role = "user"; content = "Hello gateway" }) } | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/chat -ContentType "application/json" -Body $body
Invoke-RestMethod -Method Get -Uri http://127.0.0.1:8000/v1/usage
```

Run tests with:

```powershell
python -m pytest -q
```

## Run the agent benchmark

```powershell
python -m ai_gateway.evaluation --output reports
```

The benchmark runs 20 fixed calculator and product-lookup tasks through the gateway under always-cheap, always-strong, and rule-based router policies. It writes per-task results to `reports/evaluation_results.csv`, a cost-versus-pass-rate summary to `reports/evaluation_summary.md`, and a chart to `reports/evaluation_tradeoff.png`. This first benchmark uses deterministic mock models and an agent test double; its scores and costs are illustrative, not measurements of real model quality.

## Project phases

1. **Gateway, routing, and reliability:** chat endpoint, rule-based tiers, provider retries/fallback, and usage telemetry (implemented).
2. **Cache and agent evaluations:** in-memory response cache and a 20-task tool-agent mock benchmark (implemented).
3. **Compare and package:** cost/pass-rate report, Docker image definition, and cross-platform CI (implemented).
4. **Live deployment:** configure a real provider and choose a deployment target before publishing a live service.

Keep real API keys in a local `.env` file. `.env` is ignored by Git; never put secrets in source code.
