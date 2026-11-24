export type View = 'overview' | 'models' | 'benchmark' | 'results' | 'compare' | 'history' | 'settings' | 'tests';
export type AnyObject = Record<string, unknown>;

export interface Model {
  id: string;
  name: string;
  provider: string;
  endpoint: string;
  enabled: boolean;
  contextWindow?: number;
  temperature?: number;
  maxTokens?: number;
  raw: AnyObject;
}

export interface TestCase {
  id: string;
  title: string;
  category: string;
  difficulty: string;
  version: string;
  maxTokens?: number;
  timeout?: number;
  tags: string[];
  prompt?: string;
  metadata: AnyObject;
}

export interface Run {
  id: string;
  name: string;
  status: string;
  createdAt?: string;
  finishedAt?: string;
  modelIds: string[];
  score?: number;
  completed: number;
  total: number;
  passCount?: number;
  categoryScores: Record<string, number>;
  raw: AnyObject;
}

export interface CaseResult {
  id: string;
  testId: string;
  testTitle: string;
  category: string;
  modelId: string;
  score?: number;
  status: string;
  elapsedMs?: number;
  tokens?: number;
  response?: string;
  details?: string;
  raw: AnyObject;
}

export interface RunDetail extends Run {
  results: CaseResult[];
}

export interface ProgressUpdate {
  type: string;
  status?: string;
  runId?: string;
  completed?: number;
  total?: number;
  score?: number;
  message?: string;
  testId?: string;
  modelId?: string;
  at: number;
}

export interface PerformanceLevel {
  concurrency: number;
  aggregateOutputTps?: number;
  requestsPerSecond?: number;
  meanTtftMs?: number;
  requestsCompleted?: number;
  tokenSource?: string;
}

export interface PerformanceRecord {
  id: string;
  modelId: string;
  createdAt?: string;
  levels: PerformanceLevel[];
  raw: AnyObject;
}
