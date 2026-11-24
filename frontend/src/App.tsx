import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity, ArrowRight, BarChart3, Boxes, ChevronDown, Command, Database, FlaskConical,
  GitCompareArrows, History, LayoutDashboard, Menu, Play, RefreshCw, Settings2,
  ShieldCheck, X,
} from 'lucide-react';
import { api, normalizeEvent } from './api';
import type { AnyObject, Model, ProgressUpdate, Run, RunDetail, TestCase, View } from './types';
import { IconButton } from './ui';
import {
  BenchmarkPage, ComparePage, HistoryPage, ModelDialog, ModelsPage,
  OverviewPage, ResultsPage, SettingsPage, TestsPage,
} from './pages';

const NAV = [
  { label: 'WORKSPACE', items: [
    { id: 'overview', text: 'Overview', icon: LayoutDashboard },
    { id: 'models', text: 'Models', icon: Boxes },
    { id: 'benchmark', text: 'Benchmark', icon: Play },
    { id: 'results', text: 'Results', icon: BarChart3 },
    { id: 'compare', text: 'Compare', icon: GitCompareArrows },
  ] },
  { label: 'LIBRARY', items: [
    { id: 'history', text: 'History', icon: History },
    { id: 'tests', text: 'Test Explorer', icon: Database },
    { id: 'settings', text: 'Settings', icon: Settings2 },
  ] },
] as const;

const TERMINAL = new Set(['completed', 'complete', 'succeeded', 'success', 'done', 'failed', 'error', 'cancelled', 'canceled', 'stopped', 'paused', 'interrupted']);

export default function App() {
  const [view, setView] = useState<View>('overview');
  const [models, setModels] = useState<Model[]>([]);
  const [tests, setTests] = useState<TestCase[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [overview, setOverview] = useState<AnyObject>({});
  const [dataset, setDataset] = useState<AnyObject>({});
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [selectedRun, setSelectedRun] = useState<RunDetail | null>(null);
  const selectedRunIdRef = useRef<string | null>(null);
  selectedRunIdRef.current = selectedRunId;
  const [detailLoading, setDetailLoading] = useState(false);
  const [liveRunId, setLiveRunId] = useState<string | null>(null);
  const [liveConnection, setLiveConnection] = useState<'connected' | 'connecting' | 'reconnecting' | 'idle'>('idle');
  const [events, setEvents] = useState<ProgressUpdate[]>([]);
  const [launching, setLaunching] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [modelDialog, setModelDialog] = useState<Model | 'new' | null>(null);
  const [mobileMenu, setMobileMenu] = useState(false);
  const [toast, setToast] = useState<{ message: string; error: boolean } | null>(null);
  const toastTimeout = useRef<ReturnType<typeof setTimeout> | null>(null);

  const notify = useCallback((message: string, error = false) => {
    setToast({ message, error });
    if (toastTimeout.current) clearTimeout(toastTimeout.current);
    toastTimeout.current = setTimeout(() => setToast(null), 5500);
  }, []);

  const refresh = useCallback(async (initial = false) => {
    if (initial) setLoading(true);
    else setRefreshing(true);
    const replies = await Promise.allSettled([api.models(), api.tests(), api.runs(), api.overview(), api.dataset()]);
    const failures: string[] = [];
    if (replies[0].status === 'fulfilled') setModels(replies[0].value);
    else failures.push(`Models: ${String(replies[0].reason)}`);
    if (replies[1].status === 'fulfilled') setTests(replies[1].value);
    else failures.push(`Tests: ${String(replies[1].reason)}`);
    if (replies[2].status === 'fulfilled') {
      const sorted = replies[2].value.sort((a, b) => (Date.parse(b.createdAt || '') || 0) - (Date.parse(a.createdAt || '') || 0));
      setRuns(sorted);
      if (initial) setLiveRunId(existing => existing ?? sorted.find(run => ['running', 'queued', 'pending', 'in_progress'].includes(run.status))?.id ?? null);
    }
    else failures.push(`Runs: ${String(replies[2].reason)}`);
    if (replies[3].status === 'fulfilled') setOverview(replies[3].value);
    if (replies[4].status === 'fulfilled') setDataset(replies[4].value);
    else failures.push(`Dataset: ${String(replies[4].reason)}`);
    setApiError(failures.length ? failures.join(' | ') : null);
    setLoading(false);
    setRefreshing(false);
  }, []);

  useEffect(() => { void refresh(true); }, [refresh]);

  useEffect(() => {
    if (!selectedRunId) { setSelectedRun(null); return; }
    let cancelled = false;
    setDetailLoading(true);
    void api.run(selectedRunId).then(run => {
      if (!cancelled && selectedRunIdRef.current === run.id) setSelectedRun(run);
    }).catch(error => {
      if (!cancelled) { setSelectedRun(null); notify(`Cannot load run: ${String(error)}`, true); }
    }).finally(() => { if (!cancelled) setDetailLoading(false); });
    return () => { cancelled = true; };
  }, [selectedRunId, notify]);

  useEffect(() => {
    if (!liveRunId) { setLiveConnection('idle'); return; }
    const source = new EventSource(api.eventsUrl(liveRunId));
    let ended = false;
    setLiveConnection('connecting');
    source.onopen = () => setLiveConnection('connected');
    const onEvent = (event: MessageEvent, fallback: string) => {
      let data: unknown;
      try { data = JSON.parse(event.data); } catch { data = { message: event.data }; }
      const message = normalizeEvent(fallback, data);
      setEvents(previous => [...previous.slice(-49), message]);
      const lifecycle = ['queued', 'started', 'running', 'resumed', 'completed', 'complete', 'done', 'failed', 'cancelled', 'interrupted', 'paused'].includes(message.type);
      setRuns(previous => previous.map(run => run.id === liveRunId ? {
        ...run,
        status: lifecycle ? (message.type === 'started' || message.type === 'resumed' ? 'running' : message.type) : run.status,
        completed: message.completed ?? run.completed,
        total: message.total ?? run.total,
        score: lifecycle ? (message.score ?? run.score) : run.score,
      } : run));
      const state = (lifecycle ? message.type : '').toLowerCase();
      if (TERMINAL.has(state) || ['run_finished', 'run_completed', 'run_failed', 'run_cancelled'].includes(message.type)) {
        ended = true;
        source.close();
        setLiveRunId(null);
        setLiveConnection('idle');
        void refresh();
        void api.run(liveRunId).then(run => {
          if (selectedRunIdRef.current === run.id) setSelectedRun(run);
        }).catch(() => undefined);
        notify(state === 'failed' || state === 'error' ? 'Benchmark run failed.' : state.includes('cancel') ? 'Benchmark run cancelled.' : 'Benchmark run finished.', state === 'failed' || state === 'error');
      }
    };
    source.onmessage = event => onEvent(event, 'progress');
    for (const eventName of ['progress', 'start', 'started', 'status', 'test_started', 'test_completed', 'result', 'complete', 'completed', 'done', 'failed', 'cancelled', 'run_completed', 'run_finished', 'run_failed', 'run_cancelled']) {
      source.addEventListener(eventName, event => onEvent(event as MessageEvent, eventName));
    }
    source.onerror = () => {
      if (!ended && source.readyState !== EventSource.CLOSED) setLiveConnection('reconnecting');
    };
    return () => { source.close(); };
  }, [liveRunId, notify, refresh]);

  useEffect(() => () => { if (toastTimeout.current) clearTimeout(toastTimeout.current); }, []);

  const navigate = (next: View) => { setView(next); setMobileMenu(false); };
  const openRun = (id: string) => { setSelectedRunId(id); navigate('results'); };

  const launch = async (payload: AnyObject) => {
    setLaunching(true);
    try {
      const run = await api.launch(payload);
      if (!run.id) throw new Error('Backend did not return a run ID.');
      setLiveRunId(run.id);
      setSelectedRunId(run.id);
      setSelectedRun(null);
      setEvents([]);
      setRuns(previous => [run, ...previous.filter(previousRun => previousRun.id !== run.id)]);
      navigate('benchmark');
      notify(`Run ${run.id.slice(0, 8)} started.`);
    } catch (error) { notify(`Could not launch run: ${String(error)}`, true); }
    finally { setLaunching(false); }
  };

  const cancelRun = async () => {
    if (!liveRunId || cancelling) return;
    setCancelling(true);
    try { await api.cancel(liveRunId); notify('Cancellation requested.'); }
    catch (error) { notify(`Could not cancel run: ${String(error)}`, true); }
    finally { setCancelling(false); }
  };

  const saveModel = async (payload: AnyObject) => {
    try {
      await api.addModel(payload);
      setModelDialog(null);
      notify('Model configuration saved.');
      void refresh();
    } catch (error) { notify(`Could not save model: ${String(error)}`, true); throw error; }
  };

  const activeRun = runs.find(run => run.id === liveRunId);
  const page = (() => {
    switch (view) {
      case 'overview': return <OverviewPage models={models} tests={tests} runs={runs} overview={overview} loading={loading} onNavigate={navigate} onOpenRun={openRun} />;
      case 'models': return <ModelsPage models={models} loading={loading} onNew={() => setModelDialog('new')} onEdit={model => setModelDialog(model)} />;
      case 'benchmark': return <BenchmarkPage models={models} tests={tests} liveRun={activeRun} liveRunId={liveRunId} liveConnection={liveConnection} events={events} launching={launching} cancelling={cancelling} onLaunch={launch} onCancel={cancelRun} onOpenRun={openRun} onNavigate={navigate} />;
      case 'results': return <ResultsPage runs={runs} tests={tests} selectedRun={selectedRun} selectedRunId={selectedRunId} loading={loading} detailLoading={detailLoading} onSelect={setSelectedRunId} onNavigate={navigate} />;
      case 'compare': return <ComparePage runs={runs} models={models} onNavigate={navigate} />;
      case 'history': return <HistoryPage runs={runs} loading={loading} onOpenRun={openRun} />;
      case 'tests': return <TestsPage tests={tests} loading={loading} />;
      case 'settings': return <SettingsPage onNotify={notify} onRefresh={() => void refresh()} datasetVersion={String(dataset.version || 'unknown')} datasetHash={String(dataset.sha256 || '')} />;
    }
  })();

  return <div className="app-shell">
    <aside className={`sidebar ${mobileMenu ? 'sidebar-open' : ''}`}>
      <div className="brand" onClick={() => navigate('overview')} role="button" tabIndex={0} onKeyDown={event => { if (event.key === 'Enter') navigate('overview'); }}>
        <div className="brand-mark"><span>N</span><i /></div>
        <div className="brand-name"><strong>NOEMA<span>100</span></strong><small>EVALUATION STUDIO</small></div>
      </div>
      <div className="workspace-switch"><div className="workspace-icon"><FlaskConical size={17} /></div><span><strong>Private workspace</strong><small>Configurable API endpoint</small></span><ChevronDown size={15} /></div>
      <nav className="primary-nav" aria-label="Main navigation">
        {NAV.map(section => <div className="nav-section" key={section.label}>
          <div className="nav-title">{section.label}</div>
          {section.items.map(item => <button key={item.id} type="button" onClick={() => navigate(item.id)}
            className={`nav-item ${view === item.id ? 'nav-active' : ''}`}>
            <item.icon size={19} strokeWidth={1.9} /><span>{item.text}</span>
            {item.id === 'tests' && tests.length > 0 && <small>{tests.length}</small>}
            {item.id === 'benchmark' && liveRunId && <span className="nav-live" />}
          </button>)}
        </div>)}
      </nav>
      <div className="sidebar-bottom">
        <div className="sidebar-info"><ShieldCheck size={16} /><span>LOCAL UI · PROVIDER MAY BE REMOTE</span></div>
        <div className="sidebar-build"><span className="dot dot-mint" /> DATASET <span>v{String(dataset.version || '—')}</span></div>
      </div>
    </aside>
    {mobileMenu && <button className="sidebar-scrim" type="button" aria-label="Close menu" onClick={() => setMobileMenu(false)} />}
    <main className="main-column">
      <header className="topbar">
        <div className="topbar-left">
          <IconButton icon={Menu} label="Open menu" onClick={() => setMobileMenu(true)} />
          <div className="breadcrumb">Workspace <span>/</span> <strong>{view === 'tests' ? 'Test Explorer' : view.charAt(0).toUpperCase() + view.slice(1)}</strong></div>
        </div>
        <div className="topbar-right">
          {liveRunId && <button className="live-chip" type="button" onClick={() => navigate('benchmark')}><Activity size={14} /> RUN ACTIVE <ArrowRight size={13} /></button>}
          <div className={`connection ${apiError ? 'connection-error' : ''}`} title={apiError || 'Backend connected'}><span className="connection-pulse" />{apiError ? 'API unavailable' : 'Connected'}</div>
          <IconButton icon={RefreshCw} label="Refresh data" onClick={() => void refresh()} disabled={refreshing} />
          <div className="topbar-divider" />
          <div className="user-avatar"><Command size={17} /></div>
        </div>
      </header>
      {apiError && <div className="api-alert"><span><strong>Backend connection issue.</strong> {apiError}</span><button onClick={() => void refresh()} type="button">Retry <ArrowRight size={14} /></button></div>}
      <div className="content">{page}</div>
      <footer className="app-footer"><span>NOEMA-100 · PRIVATE MODEL EVALUATION</span><span><span className="dot dot-mint" /> API and provider destinations are configurable</span></footer>
    </main>
    {modelDialog !== null && <ModelDialog model={modelDialog === 'new' ? undefined : modelDialog} onClose={() => setModelDialog(null)} onSave={saveModel} />}
    {toast && <div className={`toast ${toast.error ? 'toast-error' : ''}`} role="status"><span>{toast.message}</span><button type="button" aria-label="Dismiss notice" onClick={() => setToast(null)}><X size={16} /></button></div>}
  </div>;
}
