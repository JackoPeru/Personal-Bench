import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import ts from 'typescript';

const require = createRequire(import.meta.url);
for (const extension of ['.ts', '.tsx']) {
  require.extensions[extension] = (module, filename) => {
    const output = ts.transpileModule(readFileSync(filename, 'utf8'), {
      fileName: filename,
      compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS,
        jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true },
    });
    module._compile(output.outputText, filename);
  };
}
const { BenchmarkPage, HistoryPage, ResultsPage } = require('../src/pages.tsx');
const { normalizeRun, normalizeRunDetail } = require('../src/api.ts');
Object.defineProperty(globalThis, 'localStorage', { value: { getItem: () => null }, configurable: true });

test('benchmark setup enables context compaction by default and explains its cost', () => {
  const page = renderToStaticMarkup(React.createElement(BenchmarkPage, {
    models: [], tests: [], liveRunId: null, liveConnection: 'disconnected', events: [],
    launching: false, cancelling: false, onLaunch: async () => {}, onCancel: () => {},
    onOpenRun: () => {}, onNavigate: () => {},
  }));
  assert.match(page, /<input type="checkbox" aria-describedby="auto-compact-help" checked=""\/> Automatically compact context/);
  assert.match(page, /single reply can still reach its output limit/);
  assert.match(page, /Summary requests add tokens and time/);
});

test('history and saved run settings show compaction mode and count', () => {
  const detail = normalizeRunDetail({
    run: { id: 'new', status: 'completed', manifest: { auto_compact: true, model: {} } },
    summary: { compaction: { count: 2, prompt_tokens: 42, completion_tokens: 7, duration: 1.2500000000001234 } },
    results: [],
  });
  const legacy = normalizeRun({ id: 'old', status: 'completed', manifest: {},
    summary: { compaction: { count: 0 } } });
  const history = renderToStaticMarkup(React.createElement(HistoryPage, {
    runs: [detail, legacy], loading: false, onOpenRun: () => {},
  }));
  assert.match(history, /Context compaction · Enabled · 2/);
  assert.match(history, /Context compaction · Disabled · 0/);
  const results = renderToStaticMarkup(React.createElement(ResultsPage, {
    runs: [detail], tests: [], selectedRun: detail, selectedRunId: detail.id,
    loading: false, detailLoading: false, onSelect: () => {}, onNavigate: () => {},
  }));
  assert.match(results, /Enabled · 2 compactions/);
  assert.match(results, /42 \/ 7/);
  assert.match(results, /1.25 s/);
  assert.doesNotMatch(results, /1.2500000000001234/);
});
