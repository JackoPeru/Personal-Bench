import type { AnyObject, CaseResult, Model, PerformanceRecord, ProgressUpdate, Run, RunDetail, TestCase } from './types';

export const CATEGORIES = ['reasoning', 'programming', 'debugging', 'agentic', 'long_context', 'reliability', 'instruction_following'] as const;

export const categoryName = (value: string): string => ({
  reasoning: 'Reasoning', programming: 'Programming', debugging: 'Debugging', agentic: 'Agentic',
  long_context: 'Long context', reliability: 'Reliability', instruction_following: 'Instruction following',
}[value] || value.replaceAll('_', ' '));

const obj = (value: unknown): AnyObject => value && typeof value === 'object' && !Array.isArray(value) ? value as AnyObject : {};
const str = (...values: unknown[]): string => {
  for (const value of values) if (typeof value === 'string' && value.trim()) return value;
  return '';
};
const numeric = (value: unknown): number | undefined => {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() && Number.isFinite(Number(value))) return Number(value);
  return undefined;
};
const array = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
export const scoreValue = (value: unknown): number | undefined => {
  const n = numeric(value);
  return n === undefined || n < 0 || n > 1 ? undefined : n;
};
// NOEMA backend capability_score and summary.categories.*.score use 0..100,
// including the ambiguous value 1 (which means 1%, not a perfect score).
const percentScore = (value: unknown): number | undefined => {
  const n = numeric(value);
  return n === undefined || n < 0 || n > 100 ? undefined : n / 100;
};
// Historical overall_score fields may contain 0..100 percentages. Keep the
// original 0..1 interpretation for values <=1, but reject anything above 100.
const legacyOverallScore = (value: unknown): number | undefined => {
  const n = numeric(value);
  return n === undefined || n < 0 || n > 100 ? undefined : n > 1 ? n / 100 : n;
};

function items(payload: unknown, candidates: string[]): unknown[] {
  if (Array.isArray(payload)) return payload;
  const value = obj(payload);
  for (const key of [...candidates, 'items', 'data']) {
    if (Array.isArray(value[key])) return value[key] as unknown[];
    const nested = obj(value[key]);
    for (const candidate of candidates) if (Array.isArray(nested[candidate])) return nested[candidate] as unknown[];
  }
  return [];
}

export function normalizeModel(input: unknown): Model {
  const raw = obj(input);
  const config = obj(raw.config);
  const id = str(raw.id, raw.model_id, raw.slug, raw.name, raw.model);
  return {
    id, name: str(raw.display_name, raw.name, raw.model, id),
    provider: str(raw.engine, raw.provider, raw.backend, raw.type, 'OpenAI compatible'),
    endpoint: str(raw.base_url, raw.api_base_url, raw.endpoint, config.base_url, config.endpoint),
    enabled: raw.enabled !== false && raw.disabled !== true,
    contextWindow: numeric(raw.context_window ?? raw.context_length ?? config.context_window),
    temperature: numeric(raw.temperature ?? config.temperature),
    maxTokens: numeric(raw.max_tokens ?? config.max_tokens), raw,
  };
}

export function normalizeTest(input: unknown): TestCase {
  const raw = obj(input);
  const metadata = obj(raw.metadata);
  return {
    id: str(raw.id, raw.test_id), title: str(raw.title, raw.name, raw.id),
    category: str(raw.category, 'uncategorized'), difficulty: str(raw.difficulty, 'standard').toLowerCase(),
    version: str(raw.version, '1.0'), maxTokens: numeric(raw.max_tokens), timeout: numeric(raw.timeout),
    prompt: str(raw.prompt) || undefined,
    tags: array(raw.tags ?? metadata.tags).filter((item): item is string => typeof item === 'string'), metadata,
  };
}

function categories(input: unknown, percentageScale = false): Record<string, number> {
  const scores: Record<string, number> = {};
  const raw = obj(input);
  for (const [name, value] of Object.entries(raw)) {
    const score = percentageScale ? percentScore(obj(value).score ?? value) : scoreValue(obj(value).score ?? value);
    if (score !== undefined) scores[name] = score;
  }
  return scores;
}

export function normalizeRun(input: unknown): Run {
  const raw = obj(input);
  const summary = obj(raw.summary);
  const progress = obj(raw.progress);
  const manifest = obj(raw.manifest);
  const manifestModel = obj(manifest.model);
  const id = str(raw.id, raw.run_id, raw.uuid);
  const modelIds = array(raw.model_ids ?? raw.models).map(item => typeof item === 'string' ? item : str(obj(item).id, obj(item).name)).filter(Boolean);
  if (!modelIds.length && str(raw.model_id, raw.model)) modelIds.push(str(raw.model_id, raw.model));
  if (!modelIds.length && str(manifestModel.id)) modelIds.push(str(manifestModel.id));
  const expected = array(manifest.test_ids).length * (numeric(manifest.repeats) ?? 1);
  const categoryInput = raw.category_scores ?? raw.categories ?? summary.category_scores;
  return {
    id, name: str(raw.name, raw.title, raw.label, manifestModel.name && `${manifestModel.name} · ${id.slice(0, 8)}`, `Run ${id.slice(0, 8)}`),
    status: str(raw.status, progress.status, 'unknown').toLowerCase(),
    createdAt: str(raw.created_at, raw.started_at, raw.timestamp) || undefined,
    finishedAt: str(raw.finished_at, raw.completed_at, raw.updated_at) || undefined,
    modelIds,
    score: scoreValue(raw.score) ?? legacyOverallScore(raw.overall_score) ?? scoreValue(raw.aggregate_score)
      ?? scoreValue(summary.score) ?? legacyOverallScore(summary.overall_score) ?? percentScore(summary.capability_score),
    completed: numeric(raw.completed ?? raw.completed_tests ?? progress.completed ?? progress.done ?? summary.recorded ?? summary.completed) ?? 0,
    total: numeric(raw.total ?? raw.total_tests ?? progress.total ?? summary.expected) ?? expected,
    passCount: numeric(raw.passed ?? raw.pass_count ?? summary.passed ?? summary.graded),
    categoryScores: categories(categoryInput ?? summary.categories, categoryInput === undefined), raw,
  };
}

export function normalizeCaseResult(input: unknown): CaseResult {
  const raw = obj(input);
  const grade = obj(raw.grade);
  return {
    id: str(raw.id, raw.result_id, raw.test_id), testId: str(raw.test_id, raw.case_id, raw.id),
    testTitle: str(raw.test_title, raw.title, raw.test_id, raw.case_id),
    category: str(raw.category, 'uncategorized'), modelId: str(raw.model_id, raw.model),
    score: scoreValue(raw.score ?? grade.score), status: str(raw.status, grade.status, 'unknown'),
    elapsedMs: numeric(raw.elapsed_ms ?? raw.latency_ms ?? raw.duration_ms ?? (typeof raw.duration === 'number' ? raw.duration * 1000 : undefined)),
    tokens: numeric(raw.output_tokens ?? raw.tokens_generated ?? raw.completion_tokens ?? raw.tokens),
    response: str(raw.response, raw.output, raw.answer) || undefined,
    details: str(obj(raw.details).details, raw.details, grade.details, raw.error) || undefined, raw,
  };
}

export function normalizeRunDetail(payload: unknown): RunDetail {
  const envelope = obj(payload);
  const inner = obj(envelope.run);
  const root = Object.keys(inner).length ? { ...envelope, ...inner } : envelope;
  const run = normalizeRun(root);
  const perTest = obj(obj(root.summary).tests);
  const manifestModel = obj(obj(root.manifest).model);
  const modelId = str(root.model_id, manifestModel.id, run.modelIds[0]);
  const results = items(root, ['results', 'test_results', 'cases', 'evaluations']).map(input => {
    const result = normalizeCaseResult(input);
    const category = str(obj(perTest[result.testId]).category, result.category);
    return {
      ...result,
      category: result.category === 'uncategorized' ? category : result.category,
      modelId: result.modelId || modelId,
    };
  });
  return { ...run, results };
}

export function normalizeEvent(type: string, data: unknown): ProgressUpdate {
  const raw = obj(data);
  const progress = obj(raw.progress);
  const summary = obj(raw.summary);
  const event = str(raw.type, raw.event, type).toLowerCase();
  return {
    type: event, status: str(raw.status, progress.status) || undefined,
    runId: str(raw.run_id, raw.id) || undefined,
    completed: numeric(raw.completed ?? raw.completed_tests ?? progress.completed ?? raw.done),
    total: numeric(raw.total ?? raw.total_tests ?? progress.total ?? raw.planned),
    score: event === 'test_result' ? undefined : scoreValue(raw.score) ?? legacyOverallScore(raw.overall_score) ?? percentScore(summary.capability_score),
    message: str(raw.message, raw.detail, raw.error, raw.test_title) || undefined,
    testId: str(raw.test_id, raw.case_id) || undefined,
    modelId: str(raw.model_id, raw.model) || undefined, at: Date.now(),
  };
}

export function normalizePerformance(input: unknown): PerformanceRecord {
  const raw = obj(input);
  const summary = obj(raw.summary);
  const model = obj(summary.model);
  return {
    id: str(raw.id),
    modelId: str(raw.model_id, model.id),
    createdAt: str(raw.created_at, summary.started_at) || undefined,
    levels: array(summary.levels).map(inputLevel => {
      const level = obj(inputLevel);
      return {
        concurrency: numeric(level.concurrency) ?? 0,
        aggregateOutputTps: numeric(level.aggregate_output_tps),
        requestsPerSecond: numeric(level.requests_per_second),
        meanTtftMs: numeric(level.mean_ttft) === undefined ? undefined : numeric(level.mean_ttft)! * 1000,
        requestsCompleted: numeric(level.requests_completed),
        tokenSource: str(level.token_source) || undefined,
      };
    }).filter(level => level.concurrency > 0),
    raw,
  };
}

const endpointKey = 'noema-api-origin';
export const getApiOrigin = (): string => localStorage.getItem(endpointKey)?.trim().replace(/\/+$/, '') || '';
export const setApiOrigin = (origin: string): void => {
  const normalized = origin.trim().replace(/\/+$/, '');
  if (normalized) localStorage.setItem(endpointKey, normalized);
  else localStorage.removeItem(endpointKey);
};
export const apiUrl = (path: string): string => `${getApiOrigin()}/api${path}`;

async function request<T = unknown>(path: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch(apiUrl(path), {
    ...options,
    headers: { Accept: 'application/json', ...(options.body ? { 'Content-Type': 'application/json' } : {}), ...options.headers },
  });
  if (!response.ok) {
    const body = await response.text();
    let message = body.slice(0, 240);
    try {
      const error = obj(JSON.parse(body));
      message = str(error.detail, error.message, error.error, message);
    } catch { /* Plain-text errors are valid. */ }
    throw new Error(`${response.status} ${response.statusText}${message ? ` · ${message}` : ''}`);
  }
  if (response.status === 204) return undefined as T;
  const text = await response.text();
  return text ? JSON.parse(text) as T : undefined as T;
}

export const api = {
  dataset: async (): Promise<AnyObject> => obj(await request('/dataset')),
  overview: async (): Promise<AnyObject> => obj(await request('/overview')),
  models: async (): Promise<Model[]> => items(await request('/models'), ['models']).map(normalizeModel).filter(model => model.id),
  tests: async (): Promise<TestCase[]> => items(await request('/tests'), ['tests']).map(normalizeTest).filter(test => test.id),
  test: async (id: string): Promise<TestCase> => normalizeTest(await request(`/tests/${encodeURIComponent(id)}`)),
  runs: async (): Promise<Run[]> => items(await request('/runs?limit=1000'), ['runs']).map(normalizeRun).filter(run => run.id),
  run: async (id: string): Promise<RunDetail> => normalizeRunDetail(await request(`/runs/${encodeURIComponent(id)}`)),
  addModel: async (payload: AnyObject): Promise<unknown> => request('/models', { method: 'POST', body: JSON.stringify(payload) }),
  launch: async (payload: AnyObject): Promise<Run> => {
    const result = await request(`/runs`, { method: 'POST', body: JSON.stringify(payload) });
    const envelope = obj(result);
    return normalizeRun(Object.keys(obj(envelope.run)).length ? envelope.run : result);
  },
  cancel: async (id: string): Promise<unknown> => request(`/runs/${encodeURIComponent(id)}/cancel`, { method: 'POST' }),
  compare: async (a: string, b: string): Promise<unknown> => request(`/compare?run_a=${encodeURIComponent(a)}&run_b=${encodeURIComponent(b)}`),
  performance: async (modelId?: string): Promise<PerformanceRecord[]> =>
    items(await request(`/performance${modelId ? `?model_id=${encodeURIComponent(modelId)}` : ''}`), ['performance']).map(normalizePerformance),
  measurePerformance: async (modelId: string): Promise<PerformanceRecord> =>
    normalizePerformance(await request('/performance', { method: 'POST', body: JSON.stringify({ model_id: modelId, concurrencies: [1, 2, 4, 8] }) })),
  reportUrl: (id: string, format: 'json' | 'csv' | 'html' | 'pdf'): string => apiUrl(`/reports/${encodeURIComponent(id)}?format=${format}`),
  eventsUrl: (id: string): string => apiUrl(`/runs/${encodeURIComponent(id)}/events`),
};
