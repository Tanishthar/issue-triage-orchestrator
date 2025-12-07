# Minimal Multi-Agent Orchestrator — Issue Triage Workflow

### Owner: Tanish

## Summary

This repository implements a minimal multi-agent orchestrator for an Issue Triage workflow:
- Input: GitHub repo + issue text
- Workflow: LLM-based severity classification → repro extraction → fix proposer → failing unit test generation → dry-run PR creation (artifact)
- Stack: FastAPI (orchestrator), Next.js + Tailwind (dashboard), Ollama LLM agent with tool calling, typed state with Pydantic, reliability layer (retries, backoff, circuit-breaker), tools (safe HTTP fetcher, mock vector store, executor sandbox), evaluation harness, WebSocket live logs.

## Quickstart (one-command)

1. Copy env (optional, falls back to mock mode if Ollama not running):
```bash
cp .env.example .env
```

Note: The system uses Ollama models only. Ensure Ollama is running locally at http://localhost:11434. If Ollama is not available, the system runs in mock mode with heuristic-based responses.

Model Selection: You can set the `DEFAULT_LLM_MODEL` environment variable to specify which Ollama model to use by default (e.g., `ollama:llama3.1`, `ollama:llama3.2`, `ollama:mistral`). If not set, it defaults to `ollama:llama3.1`. The model can also be changed via the frontend dropdown or API request.

2. Build & run:
```bash
docker compose up --build
```

3. Visit:
- Dashboard: http://localhost:3000
- Orchestrator API: http://localhost:8000

## LLM Agent Integration

The orchestrator now uses a **real LLM agent** (Ollama) with tool-driven reasoning:

### Features
- **Ollama integration**: Uses local Ollama models for all LLM operations
- **LLM-based classification**: Uses selected model to classify issue severity (low/medium/high/critical)
- **LLM-based repro extraction**: Extracts reproduction steps from issue text
- **Tool-driven reasoning**: Agent can call tools (HTTP fetcher, vector store, syntax checker) to gather context
- **Fix proposal**: LLM generates fix sketches and failing test code
- **Full observability**: All tool calls and reasoning steps are logged
- **Model switching**: Frontend dropdown to switch between Ollama models on-the-fly

### Tool Calling
The LLM agent has access to these tools:
1. **fetch_url**: Fetch content from URLs (READMEs, documentation)
2. **search_documentation**: Search vector store for relevant context
3. **check_code_syntax**: Validate generated Python code syntax

### Safety & Budget
- **Mock mode fallback**: If no API key is set, uses heuristic-based mock responses
- **Token limits**: Max 2000 tokens per LLM call
- **Timeout protection**: 5-minute timeout for API calls
- **Error handling**: Graceful degradation on API failures

### Prompts
The agent uses structured prompts for:
- Severity classification (considers impact, frequency, workarounds, security)
- Repro step extraction (numbered list format)
- Fix proposal (JSON format with fix_sketch and test_code)

See `packages/agents/llm_agent.py` for prompt details.

## Reproducible Sample Runs

### LLM Agent Demo
Run a demonstrable LLM agent workflow:
```bash
python scripts/run_llm_demo.py
```

This demonstrates:
- LLM severity classification
- LLM repro step extraction  
- Tool-driven reasoning (if README available)
- Fix proposal with test generation
- Full artifact capture

### Legacy Sample Runs
Run the provided script to execute 3 sample runs and persist artifacts:
```bash 
scripts/run_sample_runs.sh
```

Artifacts saved under `sample_runs/` and `packages/tools/_dry_prs/`. Metrics written to `metrics/metrics.json`.

## Evaluation Harness & Rubric Mapping
All agent outputs are subject to validation to ensure quality.
- Schema validation: Outputs validated against typed Pydantic schemas.
- Metrics recorded: tool_error_rate, steps_count, eval_score — persisted to metrics/metrics.json.
- Checks included:
 - schema_valid: boolean
 - unique_sources_count >= 1 (for recon flows)
 - pr_artifact_created: boolean
 - failing_unit_test_present: boolean
See packages/eval/harness.py for implementation details.

## Development & Debugging Tips 💡
- If FastAPI fails to start, confirm apps/orchestrator/Dockerfile CMD uses correct module path (e.g., apps.orchestrator.main:app).
- To inspect PR artifacts:
```bash
ls packages/tools/_dry_prs/
```
- To view metrics:
```bash 
cat metrics/metrics.json
```