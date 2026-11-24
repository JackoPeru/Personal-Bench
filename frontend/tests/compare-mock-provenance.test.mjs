import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';
import ts from 'typescript';

const frontend = join(dirname(fileURLToPath(import.meta.url)), '..');
const pages = readFileSync(join(frontend, 'src', 'pages.tsx'), 'utf8');
const app = readFileSync(join(frontend, 'src', 'App.tsx'), 'utf8');

// Exercise the actual TypeScript helper declarations without rendering a page
// or calling an endpoint. The real API fixture uses engine='Mock-only'.
const source = ts.createSourceFile('pages.tsx', pages, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
const helperNames = ['asObject', 'isMockModel', 'isSyntheticPerformance'];
const helpers = source.statements.filter(statement =>
  ts.isVariableStatement(statement) && statement.declarationList.declarations.some(declaration =>
    ts.isIdentifier(declaration.name) && helperNames.includes(declaration.name.text)));
assert.equal(helpers.length, helperNames.length, 'Missing or renamed provenance helper');
const helperSource = helpers.map(statement => statement.getText(source)).join('\n');
const compiled = ts.transpileModule(helperSource, {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS },
  fileName: 'provenance.ts',
}).outputText;
const context = { module: { exports: {} } };
runInNewContext(`${compiled}\nmodule.exports = { isSyntheticPerformance };`, context);
const { isSyntheticPerformance } = context.module.exports;

const mockModel = {
  id: 'fixture-mock', endpoint: 'mock://local',
  provider: 'Mock-only', raw: { base_url: 'mock://local', engine: 'Mock-only' },
};
const realModel = {
  id: 'fixture-real', endpoint: 'https://example.test/v1',
  provider: 'OpenAI-compatible', raw: { base_url: 'https://example.test/v1', engine: 'OpenAI-compatible' },
};
const mockRecord = {
  modelId: mockModel.id, raw: { summary: { model: { engine: 'Mock-only' } } },
};

test('fixture mock provenance comes from registered endpoint, not engine spelling', () => {
  assert.equal(isSyntheticPerformance(mockRecord, []), false, 'Reproduces the old Compare bug');
  assert.equal(isSyntheticPerformance(mockRecord, [mockModel]), true);
  assert.equal(isSyntheticPerformance({ ...mockRecord, raw: { summary: { model: { engine: 'Anything' } } } }, [mockModel]), true);
});

test('real model remains real and explicit synthetic flags remain supported', () => {
  const realRecord = { modelId: realModel.id, raw: { summary: { model: { engine: 'OpenAI-compatible' } } } };
  assert.equal(isSyntheticPerformance(realRecord, [mockModel, realModel]), false);
  assert.equal(isSyntheticPerformance({ ...realRecord, raw: { ...realRecord.raw, synthetic: true } }, [realModel]), true);
  assert.equal(isSyntheticPerformance({ ...realRecord, raw: { summary: { model: { engine: 'mock' } } } }, []), true);
  assert.equal(isSyntheticPerformance(undefined, [mockModel]), false);
});

test('App passes real models and Compare applies detection to both records', () => {
  assert.match(app, /case 'compare': return <ComparePage runs=\{runs\} models=\{models\} onNavigate=\{navigate\}/);
  const compare = pages.slice(pages.indexOf('export function ComparePage'), pages.indexOf('export function HistoryPage'));
  assert.match(compare, /ComparePage\(\{ runs, models, onNavigate \}/);
  assert.match(compare, /syntheticPerfA = isSyntheticPerformance\(perfA, models\)/);
  assert.match(compare, /syntheticPerfB = isSyntheticPerformance\(perfB, models\)/);
  assert.match(compare, /hasSyntheticPerformance = syntheticPerfA \|\| syntheticPerfB/);
});

test('Compare labels both plots and suppresses a misleading speed winner', () => {
  const compare = pages.slice(pages.indexOf('export function ComparePage'), pages.indexOf('export function HistoryPage'));
  assert.match(compare, /index === 0 \? syntheticPerfA : syntheticPerfB/);
  assert.match(compare, /hasSyntheticPerformance \? 'Includes synthetic mock throughput/);
  assert.match(compare, /hasSyntheticPerformance \? 'Includes synthetic mock latency/);
  assert.match(compare, /fastest && strongest && !hasSyntheticPerformance/);
  assert.match(compare, /hasSyntheticPerformance && <p className="performance-legend-note">Synthetic mock performance/);
});
