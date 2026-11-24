import type { ReactNode } from 'react';
import type { LucideIcon } from 'lucide-react';
import { ArrowUpRight, FileQuestion, Inbox, LoaderCircle } from 'lucide-react';
import { CATEGORIES, categoryName } from './api';
import type { PerformanceRecord } from './types';

export function SectionHeader({ eyebrow, title, description, actions }: {
  eyebrow?: string; title: string; description?: string; actions?: ReactNode;
}) {
  return <div className="section-heading">
    <div><div className="eyebrow">{eyebrow ?? 'NOEMA / STUDIO'}</div><h1>{title}</h1>{description && <p>{description}</p>}</div>
    {actions && <div className="heading-actions">{actions}</div>}
  </div>;
}

export function Panel({ title, subtitle, action, children, className = '' }: {
  title?: string; subtitle?: string; action?: ReactNode; children: ReactNode; className?: string;
}) {
  return <section className={`panel ${className}`}>
    {(title || action) && <div className="panel-header"><div><h3>{title}</h3>{subtitle && <p>{subtitle}</p>}</div>{action}</div>}
    {children}
  </section>;
}

export function IconButton({ icon: Icon, label, onClick, active, disabled }: {
  icon: LucideIcon; label: string; onClick: () => void; active?: boolean; disabled?: boolean;
}) {
  return <button type="button" className={`icon-button ${active ? 'active' : ''}`} onClick={onClick} aria-label={label} title={label} disabled={disabled}><Icon size={17} /></button>;
}

export function Button({ children, icon: Icon, tone = 'secondary', disabled, onClick, type = 'button', className = '' }: {
  children: ReactNode; icon?: LucideIcon; tone?: 'primary' | 'secondary' | 'ghost' | 'danger';
  disabled?: boolean; onClick?: () => void; type?: 'button' | 'submit'; className?: string;
}) {
  return <button type={type} onClick={onClick} disabled={disabled} className={`button button-${tone} ${className}`}>{Icon && <Icon size={16} strokeWidth={2} />}{children}</button>;
}

export function Status({ status }: { status: string }) {
  const normalized = status.toLowerCase();
  const kind = ['completed', 'complete', 'success', 'succeeded', 'done', 'passed'].includes(normalized) ? 'success'
    : ['running', 'active', 'in_progress', 'queued', 'pending', 'starting', 'cancelling'].includes(normalized) ? 'running'
    : ['error', 'failed', 'invalid'].includes(normalized) ? 'error'
    : ['cancelled', 'canceled', 'stopped'].includes(normalized) ? 'muted' : 'neutral';
  return <span className={`status-pill status-${kind}`}><span className="status-dot" />{normalized.replaceAll('_', ' ')}</span>;
}

export function Score({ value, size = 'normal' }: { value?: number; size?: 'normal' | 'large' | 'tiny' }) {
  if (value === undefined) return <span className="muted">—</span>;
  const hue = value >= 0.8 ? 'var(--mint)' : value >= 0.5 ? 'var(--amber)' : 'var(--coral)';
  return <span className={`score-text score-${size}`} style={{ color: hue }}>{(value * 100).toFixed(size === 'tiny' ? 0 : 1)}%</span>;
}

export function ScoreRing({ value, size = 114 }: { value?: number; size?: number }) {
  const pct = value === undefined ? 0 : Math.max(0, Math.min(100, value * 100));
  return <div className="score-ring" style={{
    width: size, height: size,
    background: `conic-gradient(var(--mint) 0% ${pct}%, var(--surface-3) ${pct}% 100%)`,
  }}>
    <div className="score-ring-inner">{value === undefined ? <span>—</span> : <><strong>{pct.toFixed(1)}<small>%</small></strong><span>overall</span></>}</div>
  </div>;
}

export function Metric({ label, value, icon: Icon, caption, accent = 'mint' }: {
  label: string; value: ReactNode; icon: LucideIcon; caption?: string; accent?: 'mint' | 'violet' | 'blue' | 'amber';
}) {
  return <div className="metric-card">
    <div className="metric-top"><span>{label}</span><div className={`metric-icon metric-${accent}`}><Icon size={18} /></div></div>
    <div className="metric-value">{value}</div>
    <p className="metric-caption">{caption ?? 'From connected benchmark data'}</p>
  </div>;
}

export function Empty({ icon: Icon = Inbox, title, description, action }: {
  icon?: LucideIcon; title: string; description: string; action?: ReactNode;
}) {
  return <div className="empty">
    <div className="empty-icon"><Icon size={24} strokeWidth={1.7} /></div>
    <h3>{title}</h3><p>{description}</p>{action && <div className="empty-actions">{action}</div>}
  </div>;
}

export function Busy({ message = 'Loading data…' }: { message?: string }) {
  return <div className="busy"><LoaderCircle className="spin" size={19} />{message}</div>;
}

export function MiniTag({ children }: { children: ReactNode }) {
  return <span className="mini-tag">{children}</span>;
}

export function CategoryBars({ scores, showValues = true }: {
  scores: Record<string, number>; showValues?: boolean;
}) {
  const entries = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  if (!entries.length) return <Empty icon={FileQuestion} title="No category scores" description="Category breakdowns appear after a graded run is available." />;
  return <div className="category-bars">{entries.map(([key, value]) => <div className="category-bar" key={key}>
    <div className="category-bar-heading"><span>{categoryName(key)}</span>{showValues && <strong>{(value * 100).toFixed(1)}%</strong>}</div>
    <div className="bar-track"><div className="bar-fill" style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} /></div>
  </div>)}</div>;
}

export function TrendChart({ data }: { data: { label: string; value: number }[] }) {
  if (!data.length) return <Empty title="No trend available" description="Complete benchmark runs to start tracking changes over time." />;
  const width = 860, height = 245, left = 36, right = 12, top = 20, bottom = 34;
  const plotW = width - left - right, plotH = height - top - bottom;
  const x = (i: number) => left + (data.length === 1 ? plotW / 2 : i / (data.length - 1) * plotW);
  const y = (score: number) => top + (1 - score) * plotH;
  const points = data.map((point, i) => `${x(i)},${y(point.value)}`).join(' ');
  const fillPoints = `${left},${height - bottom} ${points} ${x(data.length - 1)},${height - bottom}`;
  return <div className="trend-chart"><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Overall benchmark score trend">
    <defs><linearGradient id="trendGradient" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stopColor="#64e6cb" stopOpacity=".24" /><stop offset="100%" stopColor="#64e6cb" stopOpacity="0" /></linearGradient></defs>
    {[0, .25, .5, .75, 1].map(value => <g key={value}>
      <line x1={left} x2={width - right} y1={y(value)} y2={y(value)} stroke="#273340" strokeDasharray="4 6" />
      <text x={left - 10} y={y(value) + 4} textAnchor="end" fill="#768393" fontSize="11">{Math.round(value * 100)}</text>
    </g>)}
    <polygon points={fillPoints} fill="url(#trendGradient)" />
    <polyline points={points} fill="none" stroke="#64e6cb" strokeWidth="2.7" strokeLinecap="round" strokeLinejoin="round" />
    {data.map((point, i) => <g key={`${point.label}-${i}`}><circle cx={x(i)} cy={y(point.value)} r="4.5" stroke="#101b20" strokeWidth="2.5" fill="#91ffe7"><title>{point.label}: {(point.value * 100).toFixed(1)}%</title></circle></g>)}
    {data.map((point, i) => (data.length <= 7 || i === 0 || i === data.length - 1 || i % Math.ceil(data.length / 6) === 0) && <text key={`label-${i}`} x={x(i)} y={height - 9} textAnchor="middle" fill="#768393" fontSize="11">{point.label.slice(0, 10)}</text>)}
  </svg></div>;
}

export function CategoryComparison({ a, b, aLabel, bLabel }: {
  a: Record<string, number>; b: Record<string, number>; aLabel: string; bLabel: string;
}) {
  const keys = [...new Set([...Object.keys(a), ...Object.keys(b)])];
  if (!keys.length) return <Empty title="No comparison breakdown" description="Choose two completed runs with category scores." />;
  return <div className="compare-bars">
    <div className="compare-legend"><span><i className="legend-a" />{aLabel}</span><span><i className="legend-b" />{bLabel}</span></div>
    {keys.map(key => <div className="compare-category" key={key}>
      <div className="compare-category-name">{categoryName(key)}</div>
      <div className="compare-pair"><div className="compare-track"><div className="compare-fill-a" style={{ width: `${(a[key] ?? 0) * 100}%` }} /></div><small>{a[key] === undefined ? '—' : `${(a[key] * 100).toFixed(0)}%`}</small></div>
      <div className="compare-pair"><div className="compare-track"><div className="compare-fill-b" style={{ width: `${(b[key] ?? 0) * 100}%` }} /></div><small>{b[key] === undefined ? '—' : `${(b[key] * 100).toFixed(0)}%`}</small></div>
    </div>)}
  </div>;
}

const PLOT_A = '#70ead2';
const PLOT_B = '#b9a5fc';

export function RadarComparison({ a, b }: { a: Record<string, number>; b: Record<string, number> }) {
  const dimensions = CATEGORIES.filter(category => a[category] !== undefined && b[category] !== undefined);
  if (dimensions.length < 3) return <Empty title="Radar requires three shared disciplines" description="Complete both runs across at least three common categories to draw a comparable profile." />;
  const cx = 300, cy = 175, r = 120, width = 600, height = 380;
  const pos = (i: number, scale: number) => {
    const angle = -Math.PI / 2 + i * (Math.PI * 2 / dimensions.length);
    return { x: cx + Math.cos(angle) * r * scale, y: cy + Math.sin(angle) * r * scale };
  };
  const vertices = (values: Record<string, number>, scale = 1) =>
    dimensions.map((key, i) => {
      const point = pos(i, Math.max(0, Math.min(1, values[key] ?? 0)) * scale);
      return `${point.x},${point.y}`;
    }).join(' ');
  return <div className="radar-plot">
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Radar comparison of shared benchmark disciplines">
      {[.25, .5, .75, 1].map(step => <polygon key={step} points={dimensions.map((_, i) => {
        const point = pos(i, step);
        return `${point.x},${point.y}`;
      }).join(' ')} fill="none" stroke="#344753" strokeWidth="1" strokeDasharray={step === 1 ? undefined : '3 5'} />)}
      {dimensions.map((key, i) => {
        const endpoint = pos(i, 1);
        const label = pos(i, 1.26);
        const anchor = label.x < cx - 30 ? 'end' : label.x > cx + 30 ? 'start' : 'middle';
        const title = categoryName(key);
        return <g key={key}>
          <line x1={cx} y1={cy} x2={endpoint.x} y2={endpoint.y} stroke="#344753" />
          <text x={label.x} y={label.y + 4} textAnchor={anchor} fill="#a5b5c2" fontSize="11">{title}</text>
        </g>;
      })}
      <polygon points={vertices(a)} fill={PLOT_A} fillOpacity=".16" stroke={PLOT_A} strokeWidth="2.5" />
      <polygon points={vertices(b)} fill={PLOT_B} fillOpacity=".12" stroke={PLOT_B} strokeWidth="2.5" />
      {dimensions.map((key, i) => {
        const pointA = pos(i, a[key]);
        const pointB = pos(i, b[key]);
        return <g key={key}>
          <circle cx={pointA.x} cy={pointA.y} r="4" fill={PLOT_A}><title>{categoryName(key)} baseline: {(a[key] * 100).toFixed(1)}%</title></circle>
          <circle cx={pointB.x} cy={pointB.y} r="4" fill={PLOT_B}><title>{categoryName(key)} candidate: {(b[key] * 100).toFixed(1)}%</title></circle>
        </g>;
      })}
    </svg>
    <div className="chart-legend"><span><i style={{ background: PLOT_A }} />Baseline</span><span><i style={{ background: PLOT_B }} />Candidate</span></div>
  </div>;
}

export function ScoreDistribution({ baseline, candidate }: { baseline: number[]; candidate: number[] }) {
  if (!baseline.length || !candidate.length) return <Empty title="No score distribution" description="Both runs need graded results for matching test IDs." />;
  const counts = (scores: number[]): number[] => {
    const result = [0, 0, 0, 0, 0];
    for (const score of scores) result[Math.min(4, Math.floor(Math.max(0, Math.min(1, score)) * 5))] += 1;
    return result;
  };
  const aa = counts(baseline), bb = counts(candidate), max = Math.max(1, ...aa, ...bb);
  const width = 640, height = 275, left = 39, top = 20, bottom = 49, plotHeight = height - bottom - top;
  const baseY = height - bottom;
  return <div className="distribution-plot">
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Comparison histogram of graded test scores">
      {[0,.25,.5,.75,1].map(fraction => <g key={fraction}>
        <line x1={left} x2={width-8} y1={baseY-fraction*plotHeight} y2={baseY-fraction*plotHeight} stroke="#31424e" strokeDasharray="3 5" />
        <text x={left-8} y={baseY-fraction*plotHeight+4} textAnchor="end" fontSize="11" fill="#8295a5">{Math.round(max*fraction)}</text>
      </g>)}
      {aa.map((count, i) => {
        const space = (width-left-24)/5;
        const x = left + i*space+space*.2;
        const barW = space*.26;
        const heightA = count/max*plotHeight, heightB = bb[i]/max*plotHeight;
        const label = ['0–19', '20–39', '40–59', '60–79', '80–100'][i];
        return <g key={i}>
          <rect x={x} y={baseY-heightA} width={barW} height={heightA} rx="3" fill={PLOT_A}><title>{label}% baseline: {count} tests</title></rect>
          <rect x={x+barW+4} y={baseY-heightB} width={barW} height={heightB} rx="3" fill={PLOT_B}><title>{label}% candidate: {bb[i]} tests</title></rect>
          <text x={x+barW+2} y={baseY+19} textAnchor="middle" fontSize="11" fill="#94a8b7">{label}%</text>
        </g>;
      })}
    </svg>
    <div className="chart-legend"><span><i style={{ background: PLOT_A }} />Baseline ({baseline.length})</span><span><i style={{ background: PLOT_B }} />Candidate ({candidate.length})</span></div>
  </div>;
}

type PerformanceMetric = 'throughput' | 'ttft';

export function PerformancePlot({ baseline, candidate, metric }: {
  baseline?: PerformanceRecord; candidate?: PerformanceRecord; metric: PerformanceMetric;
}) {
  const getValue = (record: PerformanceRecord | undefined, concurrency: number): number | undefined => {
    const level = record?.levels.find(level => level.concurrency === concurrency);
    return metric === 'throughput' ? level?.aggregateOutputTps : level?.meanTtftMs;
  };
  const keys = [...new Set([...baseline?.levels.map(x => x.concurrency) || [], ...candidate?.levels.map(x => x.concurrency) || []])].sort((x,y)=>x-y);
  const valid = keys.filter(key => getValue(baseline,key) !== undefined || getValue(candidate,key) !== undefined);
  if (!valid.length) return <Empty title="No measured performance" description="Run the separate performance suite to record throughput and time to first token." />;
  const max = Math.max(1, ...valid.flatMap(key => [getValue(baseline,key) ?? 0, getValue(candidate,key) ?? 0]));
  const width = 640, height = 265, left = 51, right = 20, top = 22, bottom = 42;
  const plotW = width-left-right, plotH = height-top-bottom;
  const getX = (index:number) => left + (valid.length === 1 ? plotW/2 : index/(valid.length-1)*plotW);
  const getY = (value:number) => top + (1-value/max)*plotH;
  const units = metric === 'throughput' ? 'tok/s' : 'ms';
  const plot = (record: PerformanceRecord | undefined, color: string, label: string) => {
    const points = valid.map((key,i) => ({ key, i, value:getValue(record,key) })).filter((point):point is {key:number;i:number;value:number}=>point.value!==undefined);
    if (!points.length) return null;
    return <g>
      {points.length>1 && <polyline points={points.map(p=>`${getX(p.i)},${getY(p.value)}`).join(' ')} stroke={color} fill="none" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round"/>}
      {points.map(point=><circle key={point.key} cx={getX(point.i)} cy={getY(point.value)} r="4.7" fill={color} stroke="#0f1923" strokeWidth="2"><title>{label}: concurrency {point.key}, {point.value.toFixed(2)} {units}</title></circle>)}
    </g>;
  };
  return <div className="performance-chart">
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={metric==='throughput' ? 'Aggregate output throughput by concurrency' : 'Mean time to first token by concurrency'}>
      {[0,.25,.5,.75,1].map(fraction=><g key={fraction}>
        <line x1={left} x2={width-right} y1={getY(fraction*max)} y2={getY(fraction*max)} stroke="#31424e" strokeDasharray="4 6"/>
        <text x={left-8} y={getY(fraction*max)+4} textAnchor="end" fontSize="10" fill="#8399a6">{(fraction*max).toFixed(max>100?0:1)}</text>
      </g>)}
      {valid.map((key,i)=><text key={key} x={getX(i)} y={height-17} textAnchor="middle" fontSize="12" fill="#a2b7c2">N={key}</text>)}
      {plot(baseline,PLOT_A,'Baseline')}{plot(candidate,PLOT_B,'Candidate')}
      <text x={left+3} y={10} fill="#94aab6" fontSize="10">{units}</text>
    </svg>
    <div className="chart-legend">{baseline && <span><i style={{background:PLOT_A}}/>Baseline</span>}{candidate && <span><i style={{background:PLOT_B}}/>Candidate</span>}</div>
  </div>;
}

export function ExternalLinkLabel({ children }: { children: ReactNode }) {
  return <span className="external-link-label">{children}<ArrowUpRight size={13} /></span>;
}
