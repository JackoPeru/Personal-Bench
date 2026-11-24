# NOEMA-100 · Evaluation Studio

Private, responsive React + TypeScript dashboard for the NOEMA-100 deterministic benchmark.

## Pages

| Page | Function |
| --- | --- |
| Overview | Live summary from the API, trend chart, coverage and recent runs |
| Models | Browse and add/configure OpenAI-compatible model endpoints |
| Benchmark | Select one registered model, seven categories or individual tests, seed, repeats, temperature, token and timeout limits; launch or cancel a run. Separately run the concurrency performance suite after confirming idle inference resources |
| Results | Run selection, aggregate grades, category scores, per-case filtering, grader details, response text |
| Compare | Backend comparison request, baseline/candidate category bars, seven-axis radar (shared disciplines), graded-score distribution histogram, per-test delta and measured throughput/TTFT plots |
| History | Search and paginate previous runs, open results, export JSON/CSV/HTML |
| Test Explorer | Search and filter the loaded test catalog; inspect public prompts and metadata |
| Settings | API origin, connection test, compact tables and reduced animation |

All data comes from the API. The interface never synthesizes model responses or benchmark scores.

## Development

Requires **Node.js 20.19+ or 22.12+** and npm. In PowerShell:

```powershell
cd C:\Users\matte\Desktop\Saas\benchmark\frontend
npm install
npm run dev
```

On this Windows machine, a bundled Node executable is available in LM Studio, while `npm` is not on `PATH`. A local npm CLI was provisioned in `.toolchain/package`, so these commands also work without changing machine-wide settings:

```powershell
$nodeDir = "C:\Users\matte\AppData\Local\Programs\LM Studio\resources\app\.webpack\bin"
$env:PATH = "$nodeDir;$env:PATH"
& "$nodeDir\node.exe" .toolchain/package/bin/npm-cli.js run dev
```

Replace `run dev` with `run build` to regenerate `dist`.

Open the Vite URL shown in the terminal (default: `http://127.0.0.1:5173`).
By default, Vite proxies `/api` to `http://127.0.0.1:8000`. Override this target:

```powershell
$env:VITE_API_TARGET = "http://127.0.0.1:8080"
npm run dev
```

Build for the locally hosted production app:

```powershell
npm run typecheck
npm run build
```

Serve `frontend/dist` as static files with the FastAPI server, falling back to `index.html` for unknown frontend paths. Both `/api` and the frontend should be exposed through the same local origin, so browser CORS configuration is not needed. Settings → API origin can override same-origin mode when needed.

## Backend contract

The dashboard expects these routes:

| Method | Route | Usage |
| --- | --- | --- |
| GET | `/api/overview` | Optional aggregate data; the dashboard calculates visible metrics from models/tests/runs if absent |
| GET / POST | `/api/models` | List and register/configure endpoints |
| GET | `/api/tests` | Public tests, explicit metadata only |
| GET | `/api/tests/{test_id}` | Fetch the public prompt when opening an individual Test Explorer case |
| GET / POST | `/api/runs` | List and start benchmark runs |
| GET | `/api/runs/{id}` | Run, results and summary |
| GET | `/api/runs/{id}/events` | Server-sent progress events |
| POST | `/api/runs/{id}/cancel` | Request cancellation |
| GET | `/api/compare?run_a={a}&run_b={b}` | Request comparison report |
| GET / POST | `/api/performance` | Read saved performance measurements, or run the separate suite on a registered model |
| GET | `/api/reports/{id}?format=json\|csv\|html` | Download a saved report |

The launch body is:

```json
{
  "model_id": "local-model-id",
  "seed": 100,
  "repeats": 1,
  "temperature": 0,
  "test_ids": ["R01", "P01"]
}
```

`max_tokens` and `timeout` can be added to override the original per-test limits. Model registration accepts `id`, `name`, `engine`, `provider_model`, `base_url`, `family`, `parameters`, `quantization`, `hardware`, `context_window`, `tool_protocol`, `send_seed` and an optional `api_key`.

The separate performance action sends `POST /api/performance` with `{"model_id":"...","concurrencies":[1,2,4,8]}`. It dispatches 15 requests in four groups. The interface disables the action until the user explicitly confirms the inference server has idle resources. Measurements use real backend responses and are stored independently from capability grades. Displayed token counts may be estimated if the provider does not expose usage. If two compared runs target the same registered model, one latest performance record is displayed without implying two independent measurements.

The backend may return either a bare array or an object such as `{"models":[...]}` for list endpoints. Run detail can be `{"run": {...}, "results": [...], "summary": {...}}`. The client normalizes common field variants (`run_id` or `id`, `model_id` or `model`, `score` or `overall_score`, etc.).

The SSE endpoint should send JSON messages. Both default `message` events and named `progress`, `completed`, `failed`, `cancelled`, `run_completed` and related status events are accepted. Recommended payload:

```json
{
  "type": "progress",
  "status": "running",
  "run_id": "run-identifier",
  "completed": 12,
  "total": 100,
  "message": "Grading case reasoning-012"
}
```

Terminal statuses close the stream and trigger a fresh API fetch.

## Data handling

- Only public, explicitly supported test fields are displayed. Internal oracle keys (prefixed with `_`) must be excluded by backend serialization.
- API keys are never read back or displayed; the model dialog sends a key only when a new value is entered.
- Export files come from backend report endpoints without client-side alterations.
- Browser settings are stored locally in `localStorage`; the dashboard does not require external fonts, CDNs, telemetry or LLM-as-judge services.
