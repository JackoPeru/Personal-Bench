import { useEffect, useState, type FormEvent } from 'react';
import {
  Activity, ArrowRight, ArrowUpRight, BarChart3, BookOpen,
  Check, CheckCircle2, ChevronDown, ChevronLeft, ChevronRight, CircleDot,
  Clock3, Copy, Cpu, Database, Download, ExternalLink, FileCode2, FileJson,
  GitCompareArrows, History, Layers3, ListChecks, LoaderCircle, LockKeyhole,
  Play, Plus, Radar, RotateCcw, Search, Settings2, Shield,
  Square, TerminalSquare, TrendingUp, X,
} from 'lucide-react';
import { api, CATEGORIES, categoryName, getApiOrigin, setApiOrigin } from './api';
import type { AnyObject, CaseResult, Model, PerformanceRecord, ProgressUpdate, Run, RunDetail, TestCase, View } from './types';
import {
  Button, Busy, CategoryBars, CategoryComparison, Empty, IconButton, Metric, MiniTag,
  Panel, PerformancePlot, RadarComparison, Score, ScoreDistribution, ScoreRing, SectionHeader, Status, TrendChart,
} from './ui';

const fmtDate = (date?: string): string => {
  if (!date) return '—';
  const parsed = new Date(date);
  return Number.isNaN(parsed.getTime()) ? date : new Intl.DateTimeFormat('en-GB', { day: '2-digit', month: 'short', year: 'numeric' }).format(parsed);
};
const fmtTime = (date?: string): string => {
  if (!date) return '';
  const parsed = new Date(date);
  return Number.isNaN(parsed.getTime()) ? '' : new Intl.DateTimeFormat('en-GB', { hour: '2-digit', minute: '2-digit' }).format(parsed);
};
const fmtCount = (count: number): string => new Intl.NumberFormat('en-US').format(count);
const isComplete = (status: string): boolean => ['completed', 'complete', 'succeeded', 'success', 'done'].includes(status.toLowerCase());
const isActive = (status: string): boolean => ['running', 'in_progress', 'active', 'queued', 'pending', 'starting', 'cancelling'].includes(status.toLowerCase());
const csvHint = 'Results are exported by the backend and downloaded without modification.';
const asObject = (value: unknown): AnyObject => value && typeof value === 'object' && !Array.isArray(value) ? value as AnyObject : {};
const isMockModel = (model?: Model): boolean => Boolean(model && (model.endpoint === 'mock://local' || model.raw.base_url === 'mock://local'));
const runSummary = (run: Run): AnyObject => asObject(run.raw.summary);
const runManifest = (run: Run): AnyObject => asObject(run.raw.manifest);
const compactionMode = (run: Run): string => runManifest(run).auto_compact === true ? 'Enabled' : 'Disabled';
const compactionCount = (run: Run): string => {
  const count = asObject(runSummary(run).compaction).count;
  return typeof count === 'number' && Number.isFinite(count) ? fmtCount(count) : 'Not recorded';
};
const compactionSeconds = (value: unknown): string => typeof value === 'number' && Number.isFinite(value)
  ? `${Number(value.toFixed(3))} s` : '—';
const isSyntheticRun = (run: Run): boolean => runManifest(run).synthetic === true || run.raw.synthetic === true;
const runCoverage = (run: Run): number | undefined => {
  const summary = runSummary(run);
  const coverage = summary.coverage;
  if (typeof coverage === 'number' && Number.isFinite(coverage) && coverage >= 0 && coverage <= 1) return coverage;
  return undefined;
};
const isOfficialRun = (run: Run): boolean => isComplete(run.status)
  && runSummary(run).capability_official === true && runCoverage(run) === 1
  && runManifest(run).synthetic === false && !isSyntheticRun(run);
const scoreValidity = (run: Run): string => {
  const coverage = runCoverage(run);
  if (isSyntheticRun(run)) return `Synthetic · not official${coverage === undefined ? '' : ` · ${(coverage * 100).toFixed(0)}% graded`}`;
  if (isOfficialRun(run)) return runSummary(run).ranking_comparable === true
    ? 'Official · 100% graded · runtime attested'
    : 'Official recorded · 100% graded · ranking provenance unverified';
  return `Provisional${coverage === undefined ? ' · coverage unverified' : ` · ${(coverage * 100).toFixed(0)}% graded`}`;
};
const scoreCaveat = (run: Run): string => {
  if (isSyntheticRun(run)) return 'Synthetic mock run: results do not measure model capability. Even 100% graded coverage is not an official score.';
  const coverage = runCoverage(run);
  if (coverage !== undefined && coverage < 1) return `Only ${(coverage * 100).toFixed(1)}% of expected results were graded. This is a provisional, partial-coverage score.`;
  return 'Not certified as official by the backend. Official capability requires all 100 tests fully graded in a non-synthetic run.';
};
const isSyntheticPerformance = (record?: PerformanceRecord, models: Model[] = []): boolean => {
  if (!record) return false;
  const summary = asObject(record.raw.summary);
  const identity = asObject(summary.model);
  return record.raw.synthetic === true || String(identity.engine || '').toLowerCase() === 'mock'
    || isMockModel(models.find(model => model.id === record.modelId));
};

function DownloadMenu({ runId }: { runId: string }) {
  const [open, setOpen] = useState(false);
  return <div className="download-menu">
    <Button icon={Download} onClick={() => setOpen(!open)}>Export <ChevronDown size={14} /></Button>
    {open && <div className="download-popup">
      {(['json', 'csv', 'html', 'pdf'] as const).map(format => <a key={format} href={api.reportUrl(runId, format)} download={`noema-${runId}.${format}`} onClick={() => setOpen(false)}>
        {format === 'json' ? <FileJson size={16} /> : format === 'csv' ? <FileCode2 size={16} /> : <ExternalLink size={16} />}
        {format.toUpperCase()} report<ArrowUpRight size={14} />
      </a>)}
      <small>{csvHint}</small>
    </div>}
  </div>;
}


export function OverviewPage({ models, tests, runs, overview, loading, onNavigate, onOpenRun }: {
  models: Model[]; tests: TestCase[]; runs: Run[]; overview: AnyObject; loading: boolean;
  onNavigate: (view: View) => void; onOpenRun: (id: string) => void;
}) {
  const completed = runs.filter(run => isComplete(run.status));
  const latest = completed[0];
  const trend = [...completed].reverse().filter(run => run.score !== undefined).slice(-12).map(run => ({
    label: fmtDate(run.createdAt), value: run.score!,
  }));
  const scored = completed.filter(run => run.score !== undefined);
  const avg = scored.length ? scored.reduce((sum, run) => sum + (run.score ?? 0), 0) / scored.length : undefined;
  const officialCount = scored.filter(isOfficialRun).length;
  const syntheticCount = scored.filter(isSyntheticRun).length;
  const rankingScope = asObject(overview.ranking_scope);
  const rankingCohorts = Array.isArray(overview.ranking_cohorts) ? overview.ranking_cohorts.map(asObject) : [];
  const verifiedCohorts = rankingCohorts.filter(cohort => cohort.comparable === true).length;
  const unverifiedCohorts = rankingCohorts.length - verifiedCohorts;
  const ranking = rankingScope.comparable === true && Array.isArray(overview.ranking)
    ? overview.ranking.map(asObject).filter(entry =>
      typeof entry.run_id === 'string' && entry.run_id.length > 0
      && typeof entry.capability === 'number' && Number.isFinite(entry.capability))
    : [];
  const averageCaption = !scored.length ? 'No scored completed runs yet'
    : officialCount === scored.length ? `Descriptive average across ${scored.length} runs; configurations may differ`
    : `Mixed / provisional · ${officialCount} official, ${syntheticCount} synthetic of ${scored.length} scored runs`;
  const categoryCounts = tests.reduce<Record<string, number>>((acc, test) => { acc[test.category] = (acc[test.category] ?? 0) + 1; return acc; }, {});
  const catalogCount = tests.length || (typeof overview.total_tests === 'number' ? overview.total_tests : 0);
  return <div className="page-stack">
    <SectionHeader eyebrow="EVALUATION CONTROL CENTER" title="Overview" description="Recorded scores include synthetic and partial runs; official capability requires full validated coverage."
      actions={<Button tone="primary" icon={Play} onClick={() => onNavigate('benchmark')}>New benchmark <ArrowRight size={16} /></Button>} />
    <div className="hero">
      <div className="hero-content"><div className="hero-kicker"><span className="hero-kicker-dot" /> EVALUATION SYSTEM · V1.0</div>
        <h2>Intelligence,<br /><em>measured.</em></h2>
        <p>100 original evaluations across seven disciplines. Deterministic local graders; inference may use a local, remote or synthetic mock endpoint.</p>
        <button className="hero-link" type="button" onClick={() => onNavigate('tests')}>Explore the test suite <ArrowUpRight size={17} /></button>
      </div>
      <div className="hero-graphic" aria-hidden="true"><div className="orbit orbit-1" /><div className="orbit orbit-2" /><div className="orbit orbit-3" />
        <div className="hero-center"><span>N</span><span className="hero-center-caption">100</span></div>
        <div className="orbit-dot orbit-dot-a" /><div className="orbit-dot orbit-dot-b" /><div className="orbit-dot orbit-dot-c" />
        <div className="hero-axis hero-axis-a" /><div className="hero-axis hero-axis-b" />
      </div>
      <span className="hero-coordinate mono">NOEMA / CONFIGURED ENDPOINT · 01</span>
    </div>
    <div className="metrics-grid">
      <Metric icon={ListChecks} label="TEST LIBRARY" value={loading ? '…' : fmtCount(catalogCount)} caption="7 evaluation disciplines" />
      <Metric icon={Cpu} label="REGISTERED MODELS" value={loading ? '…' : fmtCount(models.length)} caption="Saved model configurations" accent="blue" />
      <Metric icon={Layers3} label="COMPLETED RUNS" value={loading ? '…' : fmtCount(completed.length)} caption={`${runs.length} total runs recorded`} accent="violet" />
      <Metric icon={TrendingUp} label="AVERAGE RECORDED SCORE" value={<Score value={avg} size="large" />} caption={averageCaption} accent="amber" />
    </div>
    <Panel title="Current verified ranking" subtitle="Only runs in the backend's current compatible dataset, runtime and configuration cohort are ranked together.">
      {ranking.length ? <>
        <p className="muted small-text">Dataset v{String(rankingScope.dataset_version ?? 'unknown')} · fingerprint {String(rankingScope.dataset_hash ?? 'unavailable').slice(0, 12)} · {ranking.length} comparable runs. {verifiedCohorts} verified cohort(s) and {unverifiedCohorts} unverified cohort(s) in the recorded history.</p>
        <div className="table-scroller"><table className="data-table"><thead><tr><th>RANK</th><th>MODEL</th><th>CAPABILITY</th><th>RUN</th></tr></thead><tbody>
          {ranking.map((entry, index) => {
            const model = asObject(entry.model);
            const runId = String(entry.run_id);
            return <tr key={runId}>
              <td className="mono">{index + 1}</td>
              <td><div className="cell-primary">{String(model.name || model.id || 'Unknown model')}</div><div className="cell-sub mono">{String(model.id || '')}</div></td>
              <td className="mono">{(entry.capability as number).toFixed(1)}/100</td>
              <td><button type="button" className="inline-link mono" onClick={() => onOpenRun(runId)}>{runId.slice(0, 12)} <ArrowRight size={14} /></button></td>
            </tr>;
          })}
        </tbody></table></div>
      </> : <p className="muted">No verified comparable ranking is available for the current dataset and runtime. Historical, incomplete or unverified runs remain visible in History. {verifiedCohorts > 0 ? `${verifiedCohorts} verified historical cohort(s) exist, but none is selected for the current runtime.` : ''}</p>}
    </Panel>
    <div className="content-grid content-grid-wide">
      <Panel title="Recorded score trend" subtitle="Includes any provisional and synthetic completed evaluations" action={<span className="panel-period">ALL TIME <ChevronDown size={14} /></span>}>
        <TrendChart data={trend} />
      </Panel>
      <Panel title="Latest evaluation" subtitle="Most recent completed run; check score validity" className="latest-panel">
        {latest ? <div className="latest-body"><ScoreRing value={latest.score} /><div className="latest-name">{latest.name}</div>
          <div className="latest-date">{fmtDate(latest.finishedAt || latest.createdAt)}</div>
          <div className="latest-divider" />
          <div className="latest-detail"><span>Score status</span><strong>{scoreValidity(latest)}</strong></div>
          <div className="latest-detail"><span>Tests completed</span><strong>{latest.total ? `${latest.completed} / ${latest.total}` : '—'}</strong></div>
          <div className="latest-detail"><span>Models evaluated</span><strong>{latest.modelIds.length || '—'}</strong></div>
          <button className="inline-link" type="button" onClick={() => onOpenRun(latest.id)}>View results <ArrowRight size={16} /></button>
        </div> : <Empty icon={Radar} title="No evaluations yet" description="Launch your first run to see a scored result." action={<Button icon={Play} tone="primary" onClick={() => onNavigate('benchmark')}>Start a run</Button>} />}
      </Panel>
    </div>
    <div className="content-grid content-grid-wide">
      <Panel title="Evaluation coverage" subtitle="Distribution of tests across disciplines">
        {tests.length ? <div className="coverage-grid">
          {Object.entries(categoryCounts).map(([category, count], i) => <div key={category} className="coverage-item">
            <div className={`coverage-icon coverage-color-${i % 7}`}><span>{String(i + 1).padStart(2, '0')}</span></div>
            <div className="coverage-info"><strong>{categoryName(category)}</strong><small>{count} tests</small></div><span className="coverage-percent">{Math.round(count / tests.length * 100)}%</span>
          </div>)}
        </div> : <Empty title="Test library unavailable" description="Connect the backend to inspect the evaluation suite." />}
      </Panel>
      <Panel title="Recent activity" subtitle="Your latest benchmark runs" action={<button type="button" className="inline-link" onClick={() => onNavigate('history')}>View all <ArrowRight size={14} /></button>}>
        {runs.length ? <div className="activity-list">{runs.slice(0, 5).map(run => <button className="activity-row" type="button" key={run.id} onClick={() => onOpenRun(run.id)}>
          <span className={`activity-icon ${isComplete(run.status) ? 'activity-complete' : ''}`}>{isComplete(run.status) ? <CheckCircle2 size={18} /> : <Activity size={18} />}</span>
          <span className="activity-main"><strong>{run.name}</strong><small>{fmtDate(run.createdAt)} · {run.status.replaceAll('_', ' ')}</small></span>
          <Score value={run.score} /><ArrowRight size={15} className="muted" />
        </button>)}</div> : <Empty title="No activity" description="Benchmark activity appears here after you launch a run." />}
      </Panel>
    </div>
  </div>;
}

export function ModelsPage({ models, loading, onNew, onEdit }: {
  models: Model[]; loading: boolean; onNew: () => void; onEdit: (model: Model) => void;
}) {
  const [query, setQuery] = useState('');
  const visible = models.filter(model => `${model.name} ${model.provider} ${model.id}`.toLowerCase().includes(query.toLowerCase()));
  return <div className="page-stack">
    <SectionHeader eyebrow="MODEL REGISTRY" title="Models" description="Manage the local or OpenAI-compatible endpoints you evaluate."
      actions={<Button tone="primary" icon={Plus} onClick={onNew}>Add model</Button>} />
    <div className="page-toolbar"><label className="search-field"><Search size={17} /><input placeholder="Search models…" value={query} onChange={e => setQuery(e.target.value)} /></label><div className="toolbar-caption"><CircleDot size={15} /> {models.length} configured</div></div>
    {loading ? <Busy /> : visible.length ? <div className="model-grid">{visible.map(model => <article className="model-card" key={model.id}>
      <div className="model-card-top"><span className="model-symbol"><Cpu size={22} /></span><span className="model-state"><i />Registered · not health-checked</span></div>
      <h3>{model.name}</h3><p className="mono model-id">{model.id}</p>
      <div className="model-divider" />
      <div className="model-attribute"><span>Provider</span><strong>{model.provider}</strong></div>
      <div className="model-attribute"><span>Execution</span><strong>{isMockModel(model) ? 'Synthetic mock · no real inference' : 'Configured HTTP(S) endpoint · location unverified'}</strong></div>
      <div className="model-attribute"><span>Endpoint</span><strong title={model.endpoint} className="model-endpoint">{model.endpoint || 'Not configured'}</strong></div>
      <div className="model-attribute"><span>Provider model</span><strong>{String(model.raw.provider_model || model.name)}</strong></div>
      <div className="model-attribute"><span>Quantization</span><strong>{String(model.raw.quantization || 'Not specified')}</strong></div>
      <div className="model-attribute"><span>Context window</span><strong>{model.contextWindow ? fmtCount(model.contextWindow) : 'Default'}</strong></div>
      <div className="model-attribute"><span>Reasoning / tools</span><strong>{String(model.raw.reasoning_effort ?? 'none')} · {String(model.raw.tool_protocol ?? 'native')}</strong></div>
      <div className="model-card-actions"><Button icon={Settings2} onClick={() => onEdit(model)}>Configure</Button><span className="mono small-text">CONFIGURED ENDPOINT</span></div>
    </article>)}
    <button type="button" className="model-card model-add-card" onClick={onNew}><div className="model-add-icon"><Plus size={27} /></div><strong>Connect another model</strong><span>Register an inference endpoint to start evaluating.</span><div className="inline-link">Add model <ArrowRight size={16} /></div></button></div>
      : <Empty icon={Cpu} title={models.length ? 'No matching models' : 'No models configured'} description={models.length ? 'Try another search term.' : 'Add a local model or an OpenAI-compatible API endpoint to begin.'} action={<Button tone="primary" icon={Plus} onClick={onNew}>Add model</Button>} />}
  </div>;
}

export function ModelDialog({ model, onClose, onSave }: {
  model?: Model; onClose: () => void; onSave: (payload: AnyObject) => Promise<void>;
}) {
  const [id, setId] = useState(model?.id || '');
  const [name, setName] = useState(model?.name || '');
  const [engine, setEngine] = useState(model?.provider || 'OpenAI-compatible');
  const [providerModel, setProviderModel] = useState(String(model?.raw.provider_model || ''));
  const [family, setFamily] = useState(String(model?.raw.family || ''));
  const [parameters, setParameters] = useState(String(model?.raw.parameters || ''));
  const [quantization, setQuantization] = useState(String(model?.raw.quantization || ''));
  const [hardware, setHardware] = useState(String(model?.raw.hardware || ''));
  const [toolProtocol, setToolProtocol] = useState(String(model?.raw.tool_protocol || 'native'));
  const [sendSeed, setSendSeed] = useState(model?.raw.send_seed === true);
  const [endpoint, setEndpoint] = useState(model?.endpoint || 'http://127.0.0.1:5000/v1');
  const [apiKey, setApiKey] = useState('');
  const [context, setContext] = useState(model?.contextWindow?.toString() || '32768');
  const [modelTemperature, setModelTemperature] = useState(model?.raw.temperature == null ? '' : String(model.raw.temperature));
  const [topP, setTopP] = useState(model?.raw.top_p == null ? '' : String(model.raw.top_p));
  const [topK, setTopK] = useState(model?.raw.top_k == null ? '' : String(model.raw.top_k));
  const [minP, setMinP] = useState(model?.raw.min_p == null ? '' : String(model.raw.min_p));
  const [reasoningEffort, setReasoningEffort] = useState(String(model?.raw.reasoning_effort ?? 'none'));
  const [thinking, setThinking] = useState(model?.raw.enable_thinking == null ? 'default' : model.raw.enable_thinking ? 'true' : 'false');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  useEffect(() => {
    const escape = (event: KeyboardEvent) => { if (event.key === 'Escape') onClose(); };
    window.addEventListener('keydown', escape);
    return () => window.removeEventListener('keydown', escape);
  }, [onClose]);
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setSaving(true); setError('');
    const payload: AnyObject = {
      id: id.trim(), name: name.trim() || id.trim(), engine: engine.trim(),
      base_url: endpoint.trim(), provider_model: providerModel.trim(),
      family: family.trim(), parameters: parameters.trim(),
      quantization: quantization.trim(), hardware: hardware.trim(),
      tool_protocol: toolProtocol, send_seed: sendSeed,
      context_window: Number(context) || 32768,
    };
    if (modelTemperature !== '') payload.temperature = Number(modelTemperature);
    if (topP !== '') payload.top_p = Number(topP);
    if (topK !== '') payload.top_k = Number(topK);
    if (minP !== '') payload.min_p = Number(minP);
    payload.reasoning_effort = reasoningEffort;
    if (thinking !== 'default') payload.enable_thinking = thinking === 'true';
    if (apiKey.trim()) payload.api_key = apiKey.trim();
    try { await onSave(payload); } catch (reason) { setError(String(reason)); } finally { setSaving(false); }
  };
  return <div className="modal-backdrop" onMouseDown={e => { if (e.target === e.currentTarget) onClose(); }}>
    <div className="modal-card" role="dialog" aria-modal="true" aria-labelledby="model-dialog-title">
      <div className="modal-heading"><div><div className="eyebrow">MODEL REGISTRY</div><h2 id="model-dialog-title">{model ? 'Configure model' : 'Connect a model'}</h2><p>OpenAI-compatible inference endpoint configuration.</p></div><IconButton icon={X} label="Close" onClick={onClose} /></div>
      <form onSubmit={submit}><div className="form-grid">
        <label className="field"><span>Model ID <b>*</b></span><input required readOnly={!!model} placeholder="qwen-local-27b" value={id} onChange={e => setId(e.target.value)} /></label>
        <label className="field"><span>Display name</span><input placeholder="Qwen local 27B" value={name} onChange={e => setName(e.target.value)} /></label>
        <label className="field"><span>Engine</span><input placeholder="TabbyAPI / llama.cpp / vLLM" value={engine} onChange={e => setEngine(e.target.value)} /></label>
        <label className="field"><span>Provider model ID</span><input placeholder="Exact ID in /v1/models" value={providerModel} onChange={e => setProviderModel(e.target.value)} /></label>
        <label className="field field-full"><span>Endpoint URL <b>*</b></span><input type="text" required placeholder="http://127.0.0.1:5000/v1" value={endpoint} onChange={e => setEndpoint(e.target.value)} /></label>
        <label className="field field-full"><span>API key</span><input type="password" autoComplete="new-password" placeholder={model ? 'Leave blank to keep existing' : 'Optional for local endpoints'} value={apiKey} onChange={e => setApiKey(e.target.value)} /></label>
        <label className="field"><span>Model family</span><input placeholder="Qwen" value={family} onChange={e => setFamily(e.target.value)} /></label>
        <div className="field-row"><label className="field"><span>Parameters</span><input placeholder="27B" value={parameters} onChange={e => setParameters(e.target.value)} /></label><label className="field"><span>Quantization</span><input placeholder="EXL3 3.07bpw" value={quantization} onChange={e => setQuantization(e.target.value)} /></label></div>
        <label className="field"><span>Hardware</span><input placeholder="2× RTX 5060 Ti 16 GB" value={hardware} onChange={e => setHardware(e.target.value)} /></label>
        <label className="field"><span>Context window</span><input type="number" min="128" value={context} onChange={e => setContext(e.target.value)} /></label>
        <label className="field"><span>Tool-call protocol</span><select value={toolProtocol} onChange={e => setToolProtocol(e.target.value)}><option value="native">Native OpenAI tools</option><option value="json">JSON fallback</option></select></label>
        <label className="toggle-field"><input type="checkbox" checked={sendSeed} onChange={e => setSendSeed(e.target.checked)} /><span className="toggle-switch" /><span>Send seed to provider</span></label>
        <label className="field"><span>Sampling temperature</span><input type="number" min="0" max="2" step="any" placeholder="0 (default)" value={modelTemperature} onChange={e => setModelTemperature(e.target.value)} /></label>
        <label className="field"><span>Top P</span><input type="number" min="0.0001" max="1" step="any" placeholder="Provider default" value={topP} onChange={e => setTopP(e.target.value)} /></label>
        <label className="field"><span>Top K</span><input type="number" min="0" max="100000" step="1" placeholder="Provider default" value={topK} onChange={e => setTopK(e.target.value)} /></label>
        <label className="field"><span>Min P</span><input type="number" min="0" max="1" step="any" placeholder="Provider default" value={minP} onChange={e => setMinP(e.target.value)} /></label>
        <label className="field"><span>Reasoning effort</span><select value={reasoningEffort} onChange={e => setReasoningEffort(e.target.value)}><option value="none">None</option><option value="low">Low</option><option value="medium">Medium</option><option value="high">High</option><option value="max">Max</option></select></label>
        <label className="field"><span>Enable thinking</span><select value={thinking} onChange={e => setThinking(e.target.value)}><option value="default">Provider default</option><option value="true">Enabled</option><option value="false">Disabled</option></select></label>
      </div>
      {error && <div className="inline-error">{error}</div>}
      <div className="modal-actions"><Button onClick={onClose}>Cancel</Button><Button tone="primary" type="submit" disabled={saving || !id.trim() || !endpoint.trim()} icon={saving ? LoaderCircle : Check}>{saving ? 'Saving…' : 'Save configuration'}</Button></div></form>
    </div>
  </div>;
}

export function BenchmarkPage({ models, tests, liveRun, liveRunId, liveConnection, events, launching, cancelling, onLaunch, onCancel, onOpenRun, onNavigate }: {
  models: Model[]; tests: TestCase[]; liveRun?: Run; liveRunId: string | null; liveConnection: string; events: ProgressUpdate[];
  launching: boolean; cancelling: boolean; onLaunch: (payload: AnyObject) => Promise<void>;
  onCancel: () => void; onOpenRun: (id: string) => void; onNavigate: (view: View) => void;
}) {
  const [modelId, setModelId] = useState('');
  const [seed, setSeed] = useState(100);
  const [repeats, setRepeats] = useState(1);
  const [temperature, setTemperature] = useState('');
  const [maxTokens, setMaxTokens] = useState('');
  const [timeout, setTimeoutValue] = useState('');
  const [timeoutMultiplier, setTimeoutMultiplier] = useState('1');
  const [autoCompact, setAutoCompact] = useState(true);
  const [categories, setCategories] = useState<Set<string>>(() => new Set(CATEGORIES));
  const [excluded, setExcluded] = useState<Set<string>>(() => new Set());
  const [showTests, setShowTests] = useState(false);
  const [dockerConfirmed, setDockerConfirmed] = useState(false);
  useEffect(() => { if (models.length && !models.some(m => m.id === modelId)) setModelId(models[0].id); }, [models, modelId]);
  const allCategories = [...new Set(tests.map(test => test.category))];
  const selected = tests.filter(test => categories.has(test.category) && !excluded.has(test.id));
  const dockerTests = selected.filter(test => test.category === 'programming' || test.category === 'debugging');
  const selectedModel = models.find(model => model.id === modelId);
  const toggleCategory = (category: string) => setCategories(current => {
    const next = new Set(current); if (next.has(category)) next.delete(category); else next.add(category); return next;
  });
  const toggleTest = (id: string) => setExcluded(current => {
    const next = new Set(current); if (next.has(id)) next.delete(id); else next.add(id); return next;
  });
  const start = () => {
    if (!modelId || !selected.length || (dockerTests.length > 0 && !dockerConfirmed)) return;
    const payload: AnyObject = { model_id: modelId, seed, repeats, auto_compact: autoCompact, test_ids: selected.map(test => test.id) };
    if (temperature !== '') payload.temperature = Number(temperature);
    if (maxTokens) payload.max_tokens = Number(maxTokens);
    if (timeout) payload.timeout = Number(timeout);
    payload.timeout_multiplier = Number(timeoutMultiplier);
    void onLaunch(payload);
  };
  const progressPct = liveRun?.total ? Math.min(100, Math.max(0, liveRun.completed / liveRun.total * 100)) : 0;
  const latestEvents = [...events].reverse().slice(0, 8);
  return <div className="page-stack">
    <SectionHeader eyebrow="EVALUATION ENGINE" title="Benchmark" description="Configure a reproducible evaluation and run it against a registered model."
      actions={<Button icon={BookOpen} onClick={() => onNavigate('tests')}>Browse test suite</Button>} />
    {liveRunId && <Panel className="live-run-panel">
      <div className="live-heading"><span className="live-indicator"><Activity size={16} /> LIVE EVALUATION</span><span className="mono muted">{liveRunId.slice(0, 16)}</span></div>
      <div className="live-stats"><div><small>CURRENT RUN</small><strong>{liveRun?.name || liveRunId.slice(0, 12)}</strong></div><div><small>COMPLETED TESTS</small><strong>{liveRun?.completed ?? 0} <span>/ {liveRun?.total || '…'}</span></strong></div><div><small>STREAM</small><strong className="live-stream-status"><span className={`dot ${liveConnection === 'connected' ? 'dot-mint' : 'dot-amber'}`} />{liveConnection}</strong></div></div>
      <div className="live-progress-track"><div style={{ width: `${progressPct}%` }} /></div>
      <div className="live-bottom"><span>{progressPct.toFixed(1)}% complete</span><div><Button icon={Square} tone="danger" disabled={cancelling} onClick={onCancel}>{cancelling ? 'Cancelling…' : 'Cancel run'}</Button><Button onClick={() => onOpenRun(liveRunId)}>View details <ArrowRight size={14} /></Button></div></div>
      {!!latestEvents.length && <div className="event-log"><div className="event-log-title"><TerminalSquare size={15} /> LIVE EVENT LOG</div>{latestEvents.map((event, i) => <div className="event-row" key={event.at + '-' + i}><span className="mono">{new Date(event.at).toLocaleTimeString('en-GB')}</span><b>{event.type.replaceAll('_', ' ')}</b><span>{event.message || event.testId || (event.completed !== undefined ? `${event.completed} / ${event.total ?? '…'} completed` : 'Event received')}</span></div>)}</div>}
    </Panel>}
    <div className="benchmark-grid">
      <div className="page-stack">
        <Panel title="01 / Select model" subtitle="Choose the model to evaluate">
          {models.length ? <div className="model-picker">{models.map(model => <button type="button" onClick={() => setModelId(model.id)} key={model.id} className={`model-option ${modelId === model.id ? 'selected' : ''}`}>
            <span className="picker-icon"><Cpu size={19} /></span><span><strong>{model.name}</strong><small>{model.provider} · {model.id}</small></span><span className="select-circle">{modelId === model.id && <Check size={13} />}</span>
          </button>)}</div> : <Empty icon={Cpu} title="No models connected" description="Configure a model endpoint before launching a benchmark." action={<Button onClick={() => onNavigate('models')}>Go to models</Button>} />}
        </Panel>
        <Panel title="02 / Test selection" subtitle="Select disciplines or individual tests">
          <div className="test-selection-heading"><span>{selected.length} / {tests.length} tests selected</span><button type="button" className="inline-link" onClick={() => { setCategories(new Set(allCategories)); setExcluded(new Set()); }}>Select all <RotateCcw size={13} /></button></div>
          <div className="discipline-grid">{allCategories.map(category => {
            const count = tests.filter(test => test.category === category).length;
            return <button type="button" className={`discipline-option ${categories.has(category) ? 'selected' : ''}`} onClick={() => toggleCategory(category)} key={category}>
              <span className="discipline-check">{categories.has(category) && <Check size={13} />}</span><span>{categoryName(category)}</span><small>{count}</small>
            </button>;
          })}</div>
          <button className="expand-tests" type="button" onClick={() => setShowTests(!showTests)}>{showTests ? 'Hide' : 'Customize'} individual tests <ChevronDown size={15} className={showTests ? 'rotated' : ''} /></button>
          {showTests && <div className="test-select-list">{tests.filter(test => categories.has(test.category)).map(test => <label className="test-select-row" key={test.id}><input type="checkbox" checked={!excluded.has(test.id)} onChange={() => toggleTest(test.id)} /><span><strong>{test.title}</strong><small>{test.id} · {categoryName(test.category)}</small></span></label>)}</div>}
          {dockerTests.length > 0 && <div className="performance-warning"><Shield size={18} /><div><strong>{dockerTests.length} selected Programming/Debugging tests require Docker</strong><p>These Python graders run in isolated Docker containers using the locally cached <code>python:3.12-alpine</code> image. No host-execution fallback exists. This dashboard cannot check Docker daemon or image availability. If Docker or the cached image is unavailable, the backend skips provider requests for these tests and records them as unsupported.</p></div></div>}
        </Panel>
      </div>
      <div className="page-stack">
        <Panel title="03 / Run parameters" subtitle="Control reproducibility and generation limits">
          <div className="parameter-grid"><label className="field"><span>Random seed</span><input type="number" step="1" value={seed} onChange={e => setSeed(Number(e.target.value))} /></label>
            <label className="field"><span>Repeats per test</span><input type="number" min="1" max="50" step="1" value={repeats} onChange={e => setRepeats(Number(e.target.value))} /></label>
            <label className="field"><span>Temperature</span><input type="number" min="0" max="2" step=".1" placeholder="Model default (0 if absent)" value={temperature} onChange={e => setTemperature(e.target.value)} /></label>
            <label className="field"><span>Minimum output token budget</span><input type="number" min="1" max="65536" step="1" placeholder="Per-test default" value={maxTokens} onChange={e => setMaxTokens(e.target.value)} /></label>
            <label className="field field-span"><span>Timeout per test (seconds)</span><input type="number" min="1" max="3600" step="1" placeholder="Per-test default" value={timeout} onChange={e => setTimeoutValue(e.target.value)} /></label>
            <label className="field"><span>Timeout multiplier</span><input type="number" min="1" max="20" step=".5" value={timeoutMultiplier} onChange={e => setTimeoutMultiplier(e.target.value)} /></label>
          </div>
          <label className="performance-confirm"><input type="checkbox" checked={autoCompact} onChange={event => setAutoCompact(event.target.checked)} aria-describedby="auto-compact-help" /> Automatically compact context</label>
          <p id="auto-compact-help" className="muted small-text">Summarizes earlier turns near the context limit, up to twice per test. A single reply can still reach its output limit. Summary requests add tokens and time.</p>
          <div className="parameter-note"><Shield size={16} /> All scores are produced by deterministic local graders, using the same seed and test definitions for each run.</div>
        </Panel>
        <Panel title="Ready to evaluate" subtitle="Review your configuration">
          <div className="review-row"><span>Model</span><strong>{selectedModel?.name || 'Not selected'}</strong></div>
          {selectedModel && <div className="review-row"><span>Inference source</span><strong>{isMockModel(selectedModel) ? 'Synthetic mock · not a real-model run' : 'Configured HTTP(S) endpoint · may be remote'}</strong></div>}
          <div className="review-row"><span>Selected tests</span><strong>{selected.length}</strong></div>
          <div className="review-row"><span>Total evaluations</span><strong>{selected.length * repeats}</strong></div>
          <div className="review-row"><span>Seed</span><strong className="mono">{seed}</strong></div>
          <div className="review-row"><span>Temperature</span><strong>{temperature || String(selectedModel?.raw.temperature ?? 0)}</strong></div>
          <div className="review-row"><span>Token / time limits</span><strong>{maxTokens ? `≥ ${maxTokens} tokens` : 'Per-test'} / {timeout ? `${timeout}s` : 'Per-test'} × {timeoutMultiplier}</strong></div>
          <div className="review-row"><span>Context compaction</span><strong>{autoCompact ? 'Enabled' : 'Disabled'}</strong></div>
          {selectedModel && <div className="review-row"><span>Reasoning / tools</span><strong>{String(selectedModel.raw.reasoning_effort ?? 'none')} · {String(selectedModel.raw.tool_protocol ?? 'native')}</strong></div>}
          <div className="launch-note"><LockKeyhole size={15} /> Deterministic graders run on the benchmark backend. Prompts go to the configured model endpoint, which may be remote; mock://local generates synthetic responses.</div>
          {dockerTests.length > 0 && <label className="performance-confirm"><input type="checkbox" checked={dockerConfirmed} onChange={event => setDockerConfirmed(event.target.checked)} /> I checked Docker and the cached python:3.12-alpine image on the backend host.</label>}
          <Button className="launch-button" icon={launching ? LoaderCircle : Play} tone="primary" disabled={launching || !!liveRunId || !modelId || !selected.length || (dockerTests.length > 0 && !dockerConfirmed) || repeats < 1 || repeats > 50 || (!!timeout && (Number(timeout) < 1 || Number(timeout) > 3600)) || (!!maxTokens && (Number(maxTokens) < 1 || Number(maxTokens) > 65536)) || !Number.isFinite(Number(timeoutMultiplier)) || Number(timeoutMultiplier) < 1 || Number(timeoutMultiplier) > 20 || (!!temperature && (Number(temperature) < 0 || Number(temperature) > 2))} onClick={start}>
            {launching ? 'Launching evaluation…' : liveRunId ? 'Evaluation in progress' : `Launch ${selected.length * repeats} evaluations`} <ArrowRight size={17} />
          </Button>
        </Panel>
      </div>
    </div>
    <PerformanceRunner models={models} capabilityActive={!!liveRunId} />
  </div>;
}

function PerformanceRunner({ models, capabilityActive }: { models: Model[]; capabilityActive: boolean }) {
  const [modelId, setModelId] = useState('');
  const [idleConfirmed, setIdleConfirmed] = useState(false);
  const [working, setWorking] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<PerformanceRecord | null>(null);
  useEffect(() => {
    if (models.length && !models.some(model => model.id === modelId)) setModelId(models[0].id);
  }, [models, modelId]);
  const runPerformance = async () => {
    if (!modelId || !idleConfirmed || working || capabilityActive) return;
    setWorking(true); setError(''); setResult(null);
    try { setResult(await api.measurePerformance(modelId)); }
    catch (reason) { setError(String(reason)); }
    finally { setWorking(false); setIdleConfirmed(false); }
  };
  const bestLevel = result?.levels.filter(level => level.aggregateOutputTps !== undefined).sort((a,b)=>(b.aggregateOutputTps ?? 0)-(a.aggregateOutputTps ?? 0))[0];
  const selectedModel = models.find(model => model.id === modelId);
  const syntheticResult = isSyntheticPerformance(result ?? undefined, models);
  return <Panel title="Separate performance suite" subtitle="Record throughput and latency at concurrency N=1, 2, 4, 8; mock endpoints produce synthetic results" className="performance-runner-panel">
    <div className="performance-runner">
      <div className="performance-control">
        <div className="performance-warning"><Shield size={18} /><div><strong>Runs concurrent inference requests</strong><p>Confirm the inference resources are idle before starting. This benchmark sends 15 requests in four concurrency groups to the selected model. Capability benchmarks must finish first.</p></div></div>
        <label className="field"><span>Model for performance measurement</span><select value={modelId} onChange={e => { setModelId(e.target.value); setResult(null); }} disabled={working}>{models.map(model => <option key={model.id} value={model.id}>{model.name} · {model.id}</option>)}</select></label>
        {isMockModel(selectedModel) && <p className="performance-legend-note">Synthetic mock selected: latency and token throughput are generated by the mock provider, not measured from an LLM.</p>}
        <label className="performance-confirm"><input type="checkbox" checked={idleConfirmed} onChange={event => setIdleConfirmed(event.target.checked)} disabled={working} /> I verified that the inference resources are idle.</label>
        <Button tone="primary" icon={working ? LoaderCircle : Activity} disabled={working || !idleConfirmed || !modelId || capabilityActive} onClick={() => void runPerformance()}>{working ? 'Measuring throughput and latency…' : 'Run performance suite'}</Button>
        {capabilityActive && <p className="muted small-text">Performance measurements are unavailable while a capability run is active.</p>}
        {error && <div className="inline-error">{error}</div>}
      </div>
      <div className="performance-output">
        {result ? <><div className="performance-kpi"><span>{syntheticResult ? 'SYNTHETIC MOCK THROUGHPUT · NOT REAL INFERENCE' : 'HIGHEST RECORDED AGGREGATE THROUGHPUT'}</span><strong>{bestLevel?.aggregateOutputTps === undefined ? '—' : `${bestLevel.aggregateOutputTps.toFixed(1)} tok/s`}</strong><small>{bestLevel ? `At N=${bestLevel.concurrency} · ${bestLevel.tokenSource?.replaceAll('_',' ') || 'Token source unknown'}` : 'No successful measurements'}</small></div>
          <PerformancePlot baseline={result} metric="throughput" />
          <div className="performance-legend-note">{syntheticResult ? 'These are mock-provider timings and synthetic token counts. They do not represent model inference speed.' : 'Recorded by the backend performance suite. Token counts may be estimated or mixed unless the inference provider reports usage.'}</div>
        </> : <Empty icon={Activity} title={working ? 'Collecting performance samples' : 'No performance run in this session'} description={working ? 'Throughput measurements are requested from the selected endpoint.' : 'After running the separate suite, measured throughput will appear here and in Compare.'} />}
      </div>
    </div>
  </Panel>;
}

function resultCategories(results: CaseResult[]): Record<string, number> {
  const accum: Record<string, { score: number; count: number }> = {};
  for (const result of results) {
    if (result.score === undefined) continue;
    const entry = accum[result.category] ?? { score: 0, count: 0 };
    entry.score += result.score; entry.count += 1;
    accum[result.category] = entry;
  }
  return Object.fromEntries(Object.entries(accum).map(([key, entry]) => [key, entry.score / entry.count]));
}

const hasInvalidGradeValue = (result: CaseResult): boolean =>
  result.score === undefined && (result.raw.score ?? asObject(result.raw.grade).score) != null;

function ResultDrawer({ result, onClose }: { result: CaseResult; onClose: () => void }) {
  return <div className="detail-drawer-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) onClose(); }}>
    <aside className="detail-drawer" role="dialog" aria-modal="true" aria-label="Test result details">
      <div className="drawer-top"><div className="eyebrow">TEST RESULT / {result.id.slice(0, 16)}</div><IconButton icon={X} label="Close details" onClick={onClose} /></div>
      <h2>{result.testTitle}</h2>
      <div className="drawer-chips"><MiniTag>{categoryName(result.category)}</MiniTag><Status status={result.status} /></div>
      <div className="drawer-score"><ScoreRing value={result.score} size={130} /><span>{hasInvalidGradeValue(result) ? 'Invalid grade value (expected 0–1)' : 'Deterministic grade'}</span></div>
      <div className="drawer-facts">
        <div><span>Test ID</span><strong className="mono">{result.testId}</strong></div>
        <div><span>Model</span><strong>{result.modelId || '—'}</strong></div>
        <div><span>Elapsed</span><strong>{result.elapsedMs === undefined ? '—' : `${Math.round(result.elapsedMs)} ms`}</strong></div>
        <div><span>Output tokens</span><strong>{result.tokens === undefined ? '—' : fmtCount(result.tokens)}</strong></div>
        <div><span>Effective tool protocol</span><strong>{String(asObject(result.raw.metrics).effective_tool_protocol ?? asObject(result.raw.metrics).tool_protocol ?? 'Not recorded')}</strong></div>
        <div><span>Tool calls parsed from text</span><strong>{asObject(result.raw.metrics).parsed_from_text === true ? 'Yes' : asObject(result.raw.metrics).parsed_from_text === false ? 'No' : 'Not recorded'}</strong></div>
        <div><span>Compactions</span><strong>{String(asObject(result.raw.metrics).compactions ?? 'Not recorded')}</strong></div>
        <div><span>Compaction tokens in / out</span><strong>{String(asObject(result.raw.metrics).compaction_prompt_tokens ?? '—')} / {String(asObject(result.raw.metrics).compaction_completion_tokens ?? '—')}</strong></div>
        <div><span>Compaction time</span><strong>{compactionSeconds(asObject(result.raw.metrics).compaction_duration)}</strong></div>
      </div>
      {result.details && <div className="drawer-section"><h3>Grader feedback</h3><p className="result-feedback">{result.details}</p></div>}
      {result.response && <div className="drawer-section"><div className="drawer-section-heading"><h3>Model response</h3><button type="button" className="inline-link" onClick={() => void navigator.clipboard.writeText(result.response || '')}><Copy size={14} /> Copy</button></div><pre className="response-pre">{result.response}</pre></div>}
      {!result.response && !result.details && <div className="drawer-section"><p className="muted">No response text or grader feedback was included by the backend.</p></div>}
    </aside>
  </div>;
}

export function ResultsPage({ runs, tests, selectedRun, selectedRunId, loading, detailLoading, onSelect, onNavigate }: {
  runs: Run[]; tests: TestCase[]; selectedRun: RunDetail | null; selectedRunId: string | null; loading: boolean; detailLoading: boolean;
  onSelect: (id: string | null) => void; onNavigate: (view: View) => void;
}) {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('all');
  const [scoreFilter, setScoreFilter] = useState('all');
  const [expanded, setExpanded] = useState<CaseResult | null>(null);
  useEffect(() => { if (!selectedRunId && runs.length) onSelect(runs[0].id); }, [onSelect, runs, selectedRunId]);
  const run = selectedRunId && selectedRun?.id === selectedRunId ? selectedRun : null;
  const summary = run ? runSummary(run) : {};
  const manifest = run ? runManifest(run) : {};
  const runtimeHashes = asObject(manifest.runtime_source_sha256);
  const runtimeFingerprintCount = ['scoring_runtime', 'runner_runtime', 'provider_openai', 'sandbox_runtime']
    .filter(key => typeof runtimeHashes[key] === 'string' && /^[a-f0-9]{64}$/.test(runtimeHashes[key] as string)).length;
  const runtimeProvenanceComplete = runtimeFingerprintCount === 4;
  const breakdown = asObject(summary.category_breakdown);
  const nonEvaluationReasons = asObject(summary.coverage_reason);
  const categories = run?.categoryScores && Object.keys(run.categoryScores).length ? run.categoryScores : resultCategories(run?.results || []);
  const filteredResults = (run?.results || []).filter(result => {
    const text = `${result.testTitle} ${result.testId} ${result.modelId} ${result.category}`.toLowerCase();
    return text.includes(query.toLowerCase()) && (category === 'all' || result.category === category)
      && (scoreFilter === 'all' || (scoreFilter === 'perfect' && result.score === 1) || (scoreFilter === 'partial' && result.score !== undefined && result.score > 0 && result.score < 1) || (scoreFilter === 'failed' && result.score === 0) || (scoreFilter === 'ungraded' && result.score === undefined));
  });
  return <div className="page-stack">
    <SectionHeader eyebrow="EVALUATION INTELLIGENCE" title="Results" description="Explore deterministic grades, inspect responses and export complete reports."
      actions={<div className="heading-actions"><Button icon={History} onClick={() => onNavigate('history')}>Run history</Button>{run && <DownloadMenu runId={run.id} />}</div>} />
    {runs.length ? <div className="run-selector-bar">
      <div><div className="eyebrow">SELECTED RUN</div><label className="select-wrap"><select value={selectedRunId || ''} onChange={event => onSelect(event.target.value)}>
        {runs.map(record => <option key={record.id} value={record.id}>{record.name} · {record.id.slice(0, 8)}</option>)}
      </select><ChevronDown size={16} /></label></div>
      {run && <div className="selected-run-meta"><span className="mono">{run.id.slice(0, 16)}</span><Status status={run.status} /></div>}
    </div> : !loading && <Empty icon={BarChart3} title="No results yet" description="Run a benchmark to generate scorecards and test-level results." action={<Button tone="primary" icon={Play} onClick={() => onNavigate('benchmark')}>Launch benchmark</Button>} />}
    {detailLoading ? <Busy message="Loading evaluation results…" /> : run && <>
      <div className="results-summary">
        <Panel className="result-score-panel"><div className="results-score-wrap"><ScoreRing value={run.score} size={150} /><div><div className="eyebrow">OVERALL RECORDED RESULT</div><h2>{run.name}</h2><p>{fmtDate(run.createdAt)} · {run.modelIds.join(', ') || 'Model unavailable'}</p><Status status={run.status} /> <MiniTag>{scoreValidity(run)}</MiniTag></div></div></Panel>
        <div className="results-stats"><Metric icon={ListChecks} label="COMPLETED TESTS" value={fmtCount(run.completed || run.results.length)} caption={run.total ? `Of ${run.total} evaluations` : 'Recorded test results'} />
          <Metric icon={CheckCircle2} label="PERFECT SCORES" value={fmtCount(run.results.filter(result => result.score === 1).length)} caption="Full credit awarded" accent="blue" />
          <Metric icon={Clock3} label="AVG. TEST LATENCY" value={run.results.some(result => result.elapsedMs !== undefined) ? `${Math.round(run.results.reduce((acc, item) => acc + (item.elapsedMs || 0), 0) / run.results.filter(item => item.elapsedMs !== undefined).length)} ms` : '—'} caption="Measured wall-clock time" accent="violet" />
        </div>
      </div>
      {!isOfficialRun(run) && <div className="result-caveat"><Shield size={16} /> {scoreCaveat(run)}</div>}
      <Panel title="Supported-only capability" subtitle="Calculated from evaluated attempts only; not an official score when coverage is incomplete">
        <div className="run-facts">
          <div><span>Supported-only score</span><strong>{typeof summary.capability_score_supported === 'number' ? `${summary.capability_score_supported.toFixed(1)}/100` : 'Not available in this saved run'}</strong></div>
          <div><span>Evaluated / supported attempts</span><strong>{typeof summary.evaluated === 'number' && typeof summary.supported === 'number' ? `${summary.evaluated} / ${summary.supported}` : 'Not recorded'}</strong></div>
          <div><span>Ranking eligibility</span><strong>{summary.ranking_comparable === true ? 'Eligible only within a matching dataset/runtime/configuration cohort' : 'Not comparable / provisional'}</strong></div>
          <div><span>Runtime provenance</span><strong>{runtimeProvenanceComplete ? 'Recorded (scoring, runner, provider and sandbox fingerprints)' : runtimeFingerprintCount === 2 || runtimeFingerprintCount === 3 ? `Legacy · ${runtimeFingerprintCount}/4 fingerprints · unverified` : `Partial or unverified · ${runtimeFingerprintCount}/4 fingerprints (four required)`}</strong></div>
          <div><span>Reasoning / protocol</span><strong>{String(manifest.reasoning_effort ?? 'none')} · {String(manifest.tool_protocol ?? 'native')}</strong></div>
          <div><span>Thinking</span><strong>{manifest.enable_thinking == null ? 'Provider default / unspecified' : manifest.enable_thinking === true ? 'Enabled' : 'Disabled'}</strong></div>
          <div><span>Not evaluated because</span><strong>{Object.entries(nonEvaluationReasons).filter(([key]) => !['graded','wrong'].includes(key)).map(([key, value]) => `${key}: ${String(value)}`).join(' · ') || 'No non-evaluation reasons recorded'}</strong></div>
        </div>
        {Object.keys(breakdown).length > 0 && <div className="table-scroller"><table className="data-table"><thead><tr><th>CATEGORY</th><th>EVALUATED</th><th>SUPPORTED</th><th>WRONG</th><th>TRUNCATED</th><th>TIMEOUT</th><th>UNSUPPORTED</th><th>CONTEXT</th><th>FORMAT</th></tr></thead><tbody>
          {Object.entries(breakdown).map(([cat, raw]) => { const b = asObject(raw); return <tr key={cat}><td>{categoryName(cat)}</td><td>{String(b.evaluated ?? '—')}</td><td>{String(b.supported ?? '—')}</td><td>{String(b.wrong ?? 0)}</td><td>{String(b.truncated ?? 0)}</td><td>{String(b.timeout ?? 0)}</td><td>{String(b.unsupported ?? 0)}</td><td>{String(b.context ?? 0)}</td><td>{String(b.format ?? 0)}</td></tr>; })}
        </tbody></table></div>}
      </Panel>
      <div className="content-grid content-grid-wide"><Panel title="Scores by discipline" subtitle="Average score of graded tests in each category"><CategoryBars scores={categories} /></Panel>
        <Panel title="Run details" subtitle="Execution metadata"><div className="run-facts">
          <div><span>Run identifier</span><strong className="mono">{run.id}</strong></div>
          <div><span>Created</span><strong>{fmtDate(run.createdAt)} {fmtTime(run.createdAt)}</strong></div>
          <div><span>Finished</span><strong>{run.finishedAt ? `${fmtDate(run.finishedAt)} ${fmtTime(run.finishedAt)}` : '—'}</strong></div>
          <div><span>Models</span><strong>{run.modelIds.join(', ') || '—'}</strong></div>
          <div><span>Status</span><Status status={run.status} /></div>
          <div><span>Sampling</span><strong>{`temperature=${String(manifest.temperature ?? 'default')} top_p=${String(manifest.top_p ?? 'default')} top_k=${String(manifest.top_k ?? 'default')} min_p=${String(manifest.min_p ?? 'default')}`}</strong></div>
          <div><span>Timeout multiplier</span><strong>{String(manifest.timeout_multiplier ?? 1)}×</strong></div>
          <div><span>Context compaction</span><strong>{compactionMode(run)} · {compactionCount(run)} compactions</strong></div>
          <div><span>Compaction tokens in / out</span><strong>{String(asObject(summary.compaction).prompt_tokens ?? '—')} / {String(asObject(summary.compaction).completion_tokens ?? '—')}</strong></div>
          <div><span>Compaction time</span><strong>{compactionSeconds(asObject(summary.compaction).duration)}</strong></div>
        </div></Panel>
      </div>
      <Panel title="Individual test results" subtitle={`${filteredResults.length} results matching your filters`}>
        <div className="panel-toolbar"><label className="search-field"><Search size={16} /><input placeholder="Search test ID, title or model…" value={query} onChange={event => setQuery(event.target.value)} /></label>
          <div className="filters-right"><label className="select-wrap compact"><select aria-label="Filter by category" value={category} onChange={event => setCategory(event.target.value)}><option value="all">All disciplines</option>{[...new Set((run.results || []).map(result => result.category))].map(value => <option key={value} value={value}>{categoryName(value)}</option>)}</select><ChevronDown size={14} /></label>
            <label className="select-wrap compact"><select aria-label="Filter by score" value={scoreFilter} onChange={event => setScoreFilter(event.target.value)}><option value="all">All scores</option><option value="perfect">Perfect</option><option value="partial">Partial</option><option value="failed">Zero</option><option value="ungraded">Ungraded</option></select><ChevronDown size={14} /></label></div></div>
        {filteredResults.length ? <div className="table-scroller"><table className="data-table"><thead><tr><th>TEST</th><th>DISCIPLINE</th><th>MODEL</th><th>TIME</th><th>GRADE</th><th>STATUS</th><th /></tr></thead><tbody>
          {filteredResults.map((result, index) => <tr className="clickable-row" key={result.id + '-' + index} onClick={() => setExpanded({ ...result, testTitle: tests.find(test => test.id === result.testId)?.title || result.testTitle })}>
            <td><div className="cell-primary">{tests.find(test => test.id === result.testId)?.title || result.testTitle}</div><div className="cell-sub mono">{result.testId}</div></td>
            <td>{categoryName(result.category)}</td><td className="mono small-text">{result.modelId || '—'}</td>
            <td className="mono small-text">{result.elapsedMs === undefined ? '—' : `${Math.round(result.elapsedMs)} ms`}</td><td>{hasInvalidGradeValue(result) ? 'Invalid grade' : <Score value={result.score} />}</td><td><Status status={result.status} /></td><td><ChevronRight size={16} /></td>
          </tr>)}</tbody></table></div> : <Empty title="No matching results" description={run.results.length ? 'Change the filters to see more test results.' : 'The backend has not returned individual test results for this run.'} />}
      </Panel>
    </>}
    {expanded && <ResultDrawer result={expanded} onClose={() => setExpanded(null)} />}
  </div>;
}

function meanPerTest(results: CaseResult[]): Map<string, number> {
  const totals = new Map<string, { sum: number; count: number }>();
  results.forEach(result => {
    if (result.score === undefined) return;
    const old = totals.get(result.testId) ?? { sum: 0, count: 0 };
    old.sum += result.score; old.count += 1; totals.set(result.testId, old);
  });
  return new Map([...totals.entries()].map(([key, value]) => [key, value.sum / value.count]));
}

export function ComparePage({ runs, models, onNavigate }: { runs: Run[]; models: Model[]; onNavigate: (view: View) => void }) {
  const completed = runs.filter(run => isComplete(run.status));
  const [aId, setAId] = useState('');
  const [bId, setBId] = useState('');
  const [detailA, setDetailA] = useState<RunDetail | null>(null);
  const [detailB, setDetailB] = useState<RunDetail | null>(null);
  const [backendComparison, setBackendComparison] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [performances, setPerformances] = useState<PerformanceRecord[]>([]);
  const [performanceError, setPerformanceError] = useState('');
  useEffect(() => {
    let stale = false;
    void api.performance().then(records => { if (!stale) setPerformances(records); })
      .catch(reason => { if (!stale) setPerformanceError(String(reason)); });
    return () => { stale = true; };
  }, []);
  const compatibility = backendComparison && typeof backendComparison === 'object'
    ? (backendComparison as AnyObject).compatibility as AnyObject | undefined : undefined;
  useEffect(() => { if (completed.length && !completed.some(run => run.id === aId)) setAId(completed[0].id); }, [completed, aId]);
  useEffect(() => { if (completed.length > 1 && (!completed.some(run => run.id === bId) || bId === aId)) setBId(completed.find(run => run.id !== aId)?.id || ''); }, [completed, aId, bId]);
  useEffect(() => {
    if (!aId || !bId || aId === bId) return;
    let stale = false;
    setBusy(true); setError('');
    Promise.allSettled([api.compare(aId, bId), api.run(aId), api.run(bId)]).then(results => {
      if (stale) return;
      if (results[0].status === 'fulfilled') setBackendComparison(results[0].value);
      else { setBackendComparison(null); setError(`Comparison endpoint: ${String(results[0].reason)}`); }
      setDetailA(results[1].status === 'fulfilled' ? results[1].value : null);
      setDetailB(results[2].status === 'fulfilled' ? results[2].value : null);
    }).finally(() => { if (!stale) setBusy(false); });
    return () => { stale = true; };
  }, [aId, bId]);
  const scoreA = detailA?.score ?? completed.find(run => run.id === aId)?.score;
  const scoreB = detailB?.score ?? completed.find(run => run.id === bId)?.score;
  const categoriesA = detailA && Object.keys(detailA.categoryScores).length ? detailA.categoryScores : resultCategories(detailA?.results || []);
  const categoriesB = detailB && Object.keys(detailB.categoryScores).length ? detailB.categoryScores : resultCategories(detailB?.results || []);
  const perA = meanPerTest(detailA?.results || []);
  const perB = meanPerTest(detailB?.results || []);
  const common = [...perA.keys()].filter(key => perB.has(key)).map(id => ({ id, a: perA.get(id)!, b: perB.get(id)! })).sort((a, b) => Math.abs(b.b - b.a) - Math.abs(a.b - a.a));
  const modelA = detailA?.modelIds[0] || completed.find(run=>run.id===aId)?.modelIds[0];
  const modelB = detailB?.modelIds[0] || completed.find(run=>run.id===bId)?.modelIds[0];
  const sameModel = Boolean(modelA && modelB && modelA === modelB);
  const perfA = performances.find(entry => entry.modelId === modelA);
  const perfB = sameModel ? undefined : performances.find(entry => entry.modelId === modelB);
  const syntheticPerfA = isSyntheticPerformance(perfA, models);
  const syntheticPerfB = isSyntheticPerformance(perfB, models);
  const hasSyntheticPerformance = syntheticPerfA || syntheticPerfB;
  const peak = (entry?: PerformanceRecord): number | undefined => entry?.levels.reduce<number | undefined>((best,level)=>
    level.aggregateOutputTps === undefined ? best : Math.max(best ?? 0, level.aggregateOutputTps), undefined);
  const peakA = peak(perfA), peakB = peak(perfB);
  const fastest = peakA !== undefined && peakB !== undefined ? peakA === peakB ? 'Tie' : peakA > peakB ? 'Baseline' : 'Candidate' : null;
  const strongest = scoreA !== undefined && scoreB !== undefined ? scoreA === scoreB ? 'Tie' : scoreA > scoreB ? 'Baseline' : 'Candidate' : null;
  return <div className="page-stack">
    <SectionHeader eyebrow="SIDE-BY-SIDE ANALYSIS" title="Compare" description="Measure changes between two completed benchmark runs, test by test." />
    {completed.length < 2 ? <Empty icon={GitCompareArrows} title="Two completed runs needed" description="Run at least two evaluations to compare performance." action={<Button tone="primary" icon={Play} onClick={() => onNavigate('benchmark')}>Launch benchmark</Button>} /> : <>
      <Panel className="compare-picker-panel"><div className="compare-pickers"><div className="compare-picker"><div className="eyebrow">RUN A · BASELINE</div><label className="select-wrap"><select value={aId} onChange={event => setAId(event.target.value)}>{completed.filter(run => run.id !== bId).map(run => <option key={run.id} value={run.id}>{run.name} · {run.id.slice(0, 8)}</option>)}</select><ChevronDown size={16} /></label><small>Reference evaluation</small></div>
        <div className="compare-versus">VS</div>
        <div className="compare-picker"><div className="eyebrow">RUN B · CANDIDATE</div><label className="select-wrap"><select value={bId} onChange={event => setBId(event.target.value)}>{completed.filter(run => run.id !== aId).map(run => <option key={run.id} value={run.id}>{run.name} · {run.id.slice(0, 8)}</option>)}</select><ChevronDown size={16} /></label><small>New evaluation</small></div></div></Panel>
      {busy ? <Busy message="Comparing both evaluations…" /> : <>
      {compatibility?.comparable === false && <div className="inline-error"><Shield size={15} /> The selected runs have different benchmark configurations. Score comparisons are not strictly equivalent. Differences: {Object.keys((compatibility.differences as AnyObject) || {}).join(', ') || 'unspecified'}.</div>}
      {((detailA && !isOfficialRun(detailA)) || (detailB && !isOfficialRun(detailB))) && <div className="result-caveat"><Shield size={16}/> At least one selected score is provisional or synthetic. Official capability requires full 100-test graded coverage and a non-synthetic run; compare these scores only with that qualification.</div>}
      <div className="comparison-summary">
        <div className="comparison-score"><span>BASELINE · RUN A</span><Score value={scoreA} size="large" /><small className="mono">{aId.slice(0, 12)}</small><small>{detailA ? scoreValidity(detailA) : 'Validity not loaded'}</small></div>
        <div className="comparison-delta"><span>SCORE DIFFERENCE</span>{scoreA !== undefined && scoreB !== undefined ? <strong className={scoreB - scoreA >= 0 ? 'positive' : 'negative'}>{scoreB - scoreA >= 0 ? '+' : ''}{((scoreB - scoreA) * 100).toFixed(1)}<small> pp</small></strong> : <strong>—</strong>}<small>Candidate vs baseline</small></div>
        <div className="comparison-score"><span>CANDIDATE · RUN B</span><Score value={scoreB} size="large" /><small className="mono">{bId.slice(0, 12)}</small><small>{detailB ? scoreValidity(detailB) : 'Validity not loaded'}</small></div>
      </div>
      <Panel title="Discipline comparison" subtitle="How performance changes across benchmark categories">
        <CategoryComparison a={categoriesA} b={categoriesB} aLabel="Baseline" bLabel="Candidate" />
      </Panel>
      <div className="content-grid">
        <Panel title="Capability radar" subtitle="Profile of shared evaluation disciplines">
          <RadarComparison a={categoriesA} b={categoriesB} />
        </Panel>
        <Panel title="Score distribution" subtitle={`${common.length} matching test IDs, five grade intervals`}>
          <ScoreDistribution baseline={common.map(item => item.a)} candidate={common.map(item => item.b)} />
        </Panel>
      </div>
      <Panel title="Test-level differences" subtitle={`${common.length} graded test IDs present in both evaluations`}>
        {common.length ? <div className="table-scroller"><table className="data-table"><thead><tr><th>TEST ID</th><th>BASELINE</th><th>CANDIDATE</th><th>CHANGE</th></tr></thead><tbody>{common.map(result => <tr key={result.id}><td className="mono small-text">{result.id}</td><td><Score value={result.a} /></td><td><Score value={result.b} /></td><td><span className={`delta-number ${result.b > result.a ? 'positive' : result.b < result.a ? 'negative' : ''}`}>{result.b >= result.a ? '+' : ''}{((result.b - result.a) * 100).toFixed(1)} pp</span></td></tr>)}</tbody></table></div>
          : <Empty title="No matching graded tests" description="Both runs need test-level results with matching IDs." />}
      </Panel>
      <Panel title="Inference performance" subtitle="Latest recorded performance per model; mock entries are synthetic, not real inference">
        {sameModel && perfA && <p className="performance-legend-note">Both runs use the same registered model. The single latest performance record is shown once; no independent per-run speed difference can be inferred.</p>}
        {!perfA && !perfB ? <Empty icon={Activity} title="No performance measurements" description="Run the separate performance suite in Benchmark to compare aggregate output throughput and time to first token." action={<Button icon={Activity} onClick={() => onNavigate('benchmark')}>Measure performance <ArrowRight size={14}/></Button>} />
          : <>
          <div className="performance-identity">{[perfA,perfB].map((entry,index) => <div key={index}><span className={index===0?'plot-dot-a':'plot-dot-b'} /><strong>{index===0?'Baseline':'Candidate'}</strong><span>{entry ? `${(index === 0 ? syntheticPerfA : syntheticPerfB) ? 'Synthetic mock · ' : ''}N=${entry.levels.map(level=>level.concurrency).join(', ')} · ${fmtDate(entry.createdAt)}` : 'No measurements'}</span></div>)}</div>
          <div className="content-grid">
            <div className="performance-plot-card"><h4>Aggregate output throughput</h4><p>{hasSyntheticPerformance ? 'Includes synthetic mock throughput; not real LLM inference speed' : 'Generated tokens per wall-clock second; higher is better'}</p><PerformancePlot baseline={perfA} candidate={perfB} metric="throughput"/></div>
            <div className="performance-plot-card"><h4>Time to first token</h4><p>{hasSyntheticPerformance ? 'Includes synthetic mock latency; not real model TTFT' : 'Mean TTFT in milliseconds; lower is better'}</p><PerformancePlot baseline={perfA} candidate={perfB} metric="ttft"/></div>
          </div>
          {fastest && strongest && !hasSyntheticPerformance && <div className="performance-leaders"><span>Highest recorded peak throughput: <strong>{fastest}</strong></span><span>{compatibility?.comparable === true ? 'Highest comparable capability score' : 'Highest recorded score (not necessarily comparable)'}: <strong>{strongest}</strong></span></div>}
          {hasSyntheticPerformance && <p className="performance-legend-note">Synthetic mock performance cannot establish real model throughput or latency; any peak comparison here is descriptive only.</p>}
          {(perfA?.levels.some(level=>level.tokenSource !== 'provider') || perfB?.levels.some(level=>level.tokenSource !== 'provider')) && <p className="performance-legend-note">Some throughput token counts are estimated or mixed because the providers did not report exact usage.</p>}
          </>}
        {performanceError && <div className="inline-error">Performance API unavailable: {performanceError}</div>}
      </Panel>
      {error && <div className="inline-error">{error}. Comparison shown using the saved run details where available.</div>}
      {backendComparison !== null && <div className="backend-comparison-note"><CheckCircle2 size={15} /> Comparison returned by the backend; this does not certify official score status.</div>}
      </>}
    </>}
  </div>;
}

export function HistoryPage({ runs, loading, onOpenRun }: {
  runs: Run[]; loading: boolean; onOpenRun: (id: string) => void;
}) {
  const [query, setQuery] = useState('');
  const [status, setStatus] = useState('all');
  const [page, setPage] = useState(1);
  const filtered = runs.filter(run => `${run.name} ${run.id} ${run.modelIds.join(' ')}`.toLowerCase().includes(query.toLowerCase()) && (status === 'all' || (status === 'completed' ? isComplete(run.status) : status === 'active' ? isActive(run.status) : !isComplete(run.status) && !isActive(run.status))));
  const perPage = 12, maxPage = Math.max(1, Math.ceil(filtered.length / perPage));
  const safePage = Math.min(page, maxPage);
  return <div className="page-stack">
    <SectionHeader eyebrow="RUN ARCHIVE" title="History" description="An audit trail of all saved evaluations, with downloadable reports." />
    <div className="page-toolbar"><label className="search-field"><Search size={17} /><input placeholder="Search run ID, name or model…" value={query} onChange={event => { setQuery(event.target.value); setPage(1); }} /></label>
      <label className="select-wrap compact"><select value={status} onChange={event => { setStatus(event.target.value); setPage(1); }}><option value="all">All statuses</option><option value="completed">Completed</option><option value="active">In progress</option><option value="other">Other</option></select><ChevronDown size={15} /></label>
      <div className="toolbar-caption"><History size={15} /> {filtered.length} runs</div></div>
    {loading ? <Busy /> : filtered.length ? <Panel className="history-panel">
      <div className="table-scroller"><table className="data-table"><thead><tr><th>RUN</th><th>MODELS</th><th>CREATED</th><th>PROGRESS</th><th>SCORE</th><th>STATUS</th><th>REPORT</th><th /></tr></thead><tbody>{filtered.slice((safePage - 1) * perPage, safePage * perPage).map(run => <tr key={run.id}>
        <td className="clickable-cell" onClick={() => onOpenRun(run.id)}><div className="cell-primary">{run.name}</div><div className="cell-sub mono">{run.id.slice(0, 16)}</div><div className="cell-sub">{scoreValidity(run)}</div><div className="cell-sub">Context compaction · {compactionMode(run)} · {compactionCount(run)}</div></td>
        <td className="mono small-text">{run.modelIds.join(', ') || '—'}</td><td>{fmtDate(run.createdAt)} <span className="cell-sub">{fmtTime(run.createdAt)}</span></td>
        <td className="mono small-text">{run.total ? `${run.completed} / ${run.total}` : '—'}</td><td><Score value={run.score} /></td><td><Status status={run.status} /></td>
        <td><div className="export-quick"><a href={api.reportUrl(run.id, 'json')} download title="Download JSON" aria-label="Download JSON"><FileJson size={17} /></a><a href={api.reportUrl(run.id, 'csv')} download title="Download CSV" aria-label="Download CSV"><Download size={17} /></a><a href={api.reportUrl(run.id, 'html')} download title="Download HTML" aria-label="Download HTML"><FileCode2 size={17} /></a></div></td>
        <td><button type="button" className="row-arrow" aria-label="Open run" onClick={() => onOpenRun(run.id)}><ArrowRight size={17} /></button></td>
      </tr>)}</tbody></table></div>
      <div className="pagination"><span>Showing {(safePage - 1) * perPage + 1}–{Math.min(safePage * perPage, filtered.length)} of {filtered.length}</span><div><IconButton icon={ChevronLeft} label="Previous page" onClick={() => setPage(current => Math.max(1, current - 1))} disabled={safePage <= 1} /><span className="mono">{safePage} / {maxPage}</span><IconButton icon={ChevronRight} label="Next page" onClick={() => setPage(current => Math.min(maxPage, current + 1))} disabled={safePage >= maxPage} /></div></div>
    </Panel> : <Empty icon={History} title={runs.length ? 'No matching runs' : 'History is empty'} description={runs.length ? 'Adjust the search or status filter.' : 'Finished and in-progress runs will be recorded here.'} />}
  </div>;
}

export function TestsPage({ tests, loading }: { tests: TestCase[]; loading: boolean }) {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('all');
  const [difficulty, setDifficulty] = useState('all');
  const [selected, setSelected] = useState<TestCase | null>(null);
  const [testLoading, setTestLoading] = useState(false);
  const [testError, setTestError] = useState('');
  const [page, setPage] = useState(1);
  const filtered = tests.filter(test => `${test.id} ${test.title} ${test.category} ${test.tags.join(' ')}`.toLowerCase().includes(query.toLowerCase()) && (category === 'all' || test.category === category) && (difficulty === 'all' || test.difficulty === difficulty));
  const perPage = 24;
  const maxPage = Math.max(1, Math.ceil(filtered.length / perPage));
  const safePage = Math.min(page, maxPage);
  const categories = [...new Set(tests.map(test => test.category))];
  const difficulties = [...new Set(tests.map(test => test.difficulty))];
  const openTest = (test: TestCase) => {
    setSelected(test);
    setTestLoading(true);
    setTestError('');
    void api.test(test.id).then(detail => {
      setSelected(current => current?.id === test.id ? { ...current, ...detail } : current);
    }).catch(error => {
      setTestError(String(error));
    }).finally(() => setTestLoading(false));
  };
  return <div className="page-stack">
    <SectionHeader eyebrow="CURATED EVALUATION LIBRARY" title="Test Explorer" description="Inspect the original cases and grading disciplines in your private benchmark."
      actions={<span className="library-count"><Database size={17} /> {tests.length} TESTS LOADED</span>} />
    <div className="test-intro"><div><span className="eyebrow">THE EVALUATION SUITE</span><h2>100 tests.<br /><em>Seven dimensions.</em></h2><p>Deterministic evaluation across reasoning, programming, debugging, agentic behavior, context, reliability and instruction following. Programming and Debugging tests require the backend's isolated Docker sandbox and the cached python:3.12-alpine image.</p></div><span className="test-intro-number">{tests.length}<span>/100</span></span></div>
    <div className="test-toolbar"><label className="search-field"><Search size={17} /><input placeholder="Search by ID, title, category or tag…" value={query} onChange={event => { setQuery(event.target.value); setPage(1); }} /></label><label className="select-wrap compact"><select value={category} onChange={event => { setCategory(event.target.value); setPage(1); }}><option value="all">All disciplines</option>{categories.map(value => <option value={value} key={value}>{categoryName(value)}</option>)}</select><ChevronDown size={15} /></label><label className="select-wrap compact"><select value={difficulty} onChange={event => { setDifficulty(event.target.value); setPage(1); }}><option value="all">All difficulties</option>{difficulties.map(value => <option key={value} value={value}>{value}</option>)}</select><ChevronDown size={15} /></label></div>
    {loading ? <Busy /> : filtered.length ? <><div className="tests-grid">{filtered.slice((safePage - 1) * perPage, safePage * perPage).map(test => <button type="button" key={test.id} onClick={() => openTest(test)} className="test-card">
      <div className="test-card-heading"><span className="mono">{test.id}</span><span className="test-version">v{test.version}</span></div>
      <h3>{test.title}</h3><p>{categoryName(test.category)}</p>
      <div className="test-card-bottom"><span className={`difficulty difficulty-${test.difficulty}`}>{test.difficulty}</span><span className="test-card-open">INSPECT <ArrowUpRight size={14} /></span></div>
    </button>)}</div><div className="pagination test-pagination"><span>Showing {(safePage - 1) * perPage + 1}–{Math.min(safePage * perPage, filtered.length)} of {filtered.length} tests</span><div><IconButton icon={ChevronLeft} label="Previous test page" onClick={() => setPage(current => Math.max(1, current - 1))} disabled={safePage <= 1} /><span className="mono">{safePage} / {maxPage}</span><IconButton icon={ChevronRight} label="Next test page" onClick={() => setPage(current => Math.min(maxPage, current + 1))} disabled={safePage >= maxPage} /></div></div></> : <Empty icon={Database} title={tests.length ? 'No matching tests' : 'Test library unavailable'} description={tests.length ? 'Clear or adjust your filters.' : 'Connect the NOEMA benchmark API to load the original test catalog.'} />}
    {selected && <div className="detail-drawer-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) setSelected(null); }}><aside className="detail-drawer" role="dialog" aria-modal="true" aria-label="Test details">
      <div className="drawer-top"><div className="eyebrow">TEST LIBRARY / {selected.id}</div><IconButton icon={X} label="Close test" onClick={() => setSelected(null)} /></div>
      <h2>{selected.title}</h2><div className="drawer-chips"><MiniTag>{categoryName(selected.category)}</MiniTag>{(selected.category === 'programming' || selected.category === 'debugging') && <MiniTag>Docker required</MiniTag>}<span className={`difficulty difficulty-${selected.difficulty}`}>{selected.difficulty}</span></div>
      <div className="drawer-facts"><div><span>Test ID</span><strong className="mono">{selected.id}</strong></div><div><span>Version</span><strong>v{selected.version}</strong></div><div><span>Max tokens</span><strong>{selected.maxTokens ?? '—'}</strong></div><div><span>Timeout</span><strong>{selected.timeout === undefined ? '—' : `${selected.timeout}s`}</strong></div></div>
      {testLoading ? <Busy message="Loading public test prompt…" /> : selected.prompt && <div className="drawer-section"><h3>Public prompt</h3><pre className="response-pre">{selected.prompt}</pre></div>}
      {testError && <div className="inline-error">{testError}</div>}
      {Object.entries(selected.metadata).filter(([key]) => !key.startsWith('_')).length > 0 && <div className="drawer-section"><h3>Metadata</h3><div className="metadata-list">{Object.entries(selected.metadata).filter(([key]) => !key.startsWith('_')).map(([key, value]) => <div key={key}><span>{key.replaceAll('_', ' ')}</span><strong>{typeof value === 'object' ? JSON.stringify(value) : String(value)}</strong></div>)}</div></div>}
      {!selected.prompt && !testLoading && !testError && <p className="drawer-note"><LockKeyhole size={16} /> The backend has not exposed the prompt for this test.</p>}
    </aside></div>}
  </div>;
}

export function SettingsPage({ onNotify, onRefresh, datasetVersion, datasetHash }: { onNotify: (message: string, error?: boolean) => void; onRefresh: () => void; datasetVersion: string; datasetHash: string }) {
  const [apiOrigin, setOrigin] = useState(getApiOrigin());
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<string | null>(null);
  const [compact, setCompact] = useState(localStorage.getItem('noema-compact') === 'true');
  const [motion, setMotion] = useState(localStorage.getItem('noema-reduce-motion') === 'true');
  const saveEndpoint = () => {
    try { if (apiOrigin && !/^https?:\/\//i.test(apiOrigin)) throw new Error('Use a complete http:// or https:// URL.'); setApiOrigin(apiOrigin); onNotify('API origin saved. Reloading interface…'); window.location.reload(); }
    catch (error) { onNotify(String(error), true); }
  };
  const testEndpoint = async () => {
    setTesting(true); setTestResult(null);
    const previous = getApiOrigin();
    try {
      setApiOrigin(apiOrigin);
      const data = await api.models();
      setTestResult(`Connected successfully · ${data.length} models returned`);
    } catch (error) { setTestResult(`Connection failed · ${String(error)}`); }
    finally { setApiOrigin(previous); setTesting(false); onRefresh(); }
  };
  const toggleCompact = (value: boolean) => { setCompact(value); localStorage.setItem('noema-compact', String(value)); document.documentElement.classList.toggle('compact-mode', value); };
  const toggleMotion = (value: boolean) => { setMotion(value); localStorage.setItem('noema-reduce-motion', String(value)); document.documentElement.classList.toggle('reduce-motion', value); };
  useEffect(() => { document.documentElement.classList.toggle('compact-mode', compact); document.documentElement.classList.toggle('reduce-motion', motion); }, [compact, motion]);
  return <div className="page-stack">
    <SectionHeader eyebrow="WORKSPACE PREFERENCES" title="Settings" description="Connection settings and interface preferences. Model inference can use a local, remote, or synthetic mock endpoint." />
    <div className="settings-layout"><div className="page-stack">
      <Panel title="Backend connection" subtitle="Configure where this dashboard sends API requests">
        <div className="settings-field"><label className="field"><span>API origin</span><input value={apiOrigin} placeholder="Same origin (recommended)" onChange={event => setOrigin(event.target.value)} /></label>
          <small>Leave empty to use <code>/api</code> on the current host. Vite proxies requests to the configured backend during development.</small></div>
        <div className="settings-actions"><Button tone="primary" icon={Check} onClick={saveEndpoint}>Save endpoint</Button><Button icon={testing ? LoaderCircle : Activity} disabled={testing} onClick={() => void testEndpoint()}>{testing ? 'Testing…' : 'Test connection'}</Button></div>
        {testResult && <div className={`settings-result ${testResult.startsWith('Connection failed') ? 'inline-error' : ''}`}>{testResult}</div>}
      </Panel>
      <Panel title="Interface preferences" subtitle="Stored locally in this browser">
        <label className="settings-toggle"><span><strong>Compact tables</strong><small>Reduce spacing in result and history tables</small></span><input type="checkbox" checked={compact} onChange={event => toggleCompact(event.target.checked)} /><i /></label>
        <label className="settings-toggle"><span><strong>Reduce animation</strong><small>Disable decorative transitions and motion</small></span><input type="checkbox" checked={motion} onChange={event => toggleMotion(event.target.checked)} /><i /></label>
      </Panel>
      <Panel title="Data and export" subtitle="Report formats supported by the backend"><div className="format-list">
        <div><span className="format-icon"><FileJson size={19} /></span><span><strong>JSON</strong><small>Structured run and test results</small></span></div>
        <div><span className="format-icon"><FileCode2 size={19} /></span><span><strong>CSV</strong><small>Tabular scores for external analysis</small></span></div>
        <div><span className="format-icon"><ExternalLink size={19} /></span><span><strong>HTML</strong><small>Portable human-readable report</small></span></div>
        <div><span className="format-icon"><FileCode2 size={19} /></span><span><strong>PDF</strong><small>Printable benchmark report with score provenance</small></span></div>
      </div></Panel>
    </div>
    <div className="page-stack"><Panel title="About NOEMA" subtitle="Private model evaluation system">
      <div className="about-brand"><div className="brand-mark"><span>N</span><i /></div><div><h3>NOEMA-100</h3><p>EVALUATION STUDIO · DATASET v{datasetVersion}</p></div></div>
      <div className="about-info"><div><span>Evaluation tests</span><strong>100 original cases</strong></div><div><span>Dataset fingerprint</span><strong className="mono" title={datasetHash || 'Not verified'}>{datasetHash ? `${datasetHash.slice(0, 12)}…` : 'Not verified'}</strong></div><div><span>Grading</span><strong>Deterministic · backend</strong></div><div><span>Context compaction default</span><strong>Enabled · per-run setting</strong></div><div><span>Execution</span><strong>Configured model endpoint</strong></div><div><span>Model responses</span><strong>Real API or synthetic mock</strong></div><div><span>Dashboard</span><strong>React + TypeScript</strong></div></div>
    </Panel><div className="settings-security"><LockKeyhole size={21} /><div><strong>Inference destination depends on your model configuration.</strong><p>The dashboard sends requests to the configured NOEMA API, which stores run data and applies deterministic graders. The selected model endpoint can be local, on a LAN or remote; external endpoints receive prompts. <code>mock://local</code> produces synthetic responses and timings, not real model measurements. No external LLM judge is used for scoring.</p></div></div></div></div>
  </div>;
}
