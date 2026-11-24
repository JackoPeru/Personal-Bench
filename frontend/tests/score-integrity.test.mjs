import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import ts from 'typescript';

// Compile production modules in memory: no browser, API, database or persisted fixtures.
const require = createRequire(import.meta.url);
for (const extension of ['.ts', '.tsx']) {
  require.extensions[extension] = (module, filename) => {
    const output = ts.transpileModule(readFileSync(filename, 'utf8'), {
      fileName: filename,
      compilerOptions: {
        target: ts.ScriptTarget.ES2022,
        module: ts.ModuleKind.CommonJS,
        jsx: ts.JsxEmit.ReactJSX,
        esModuleInterop: true,
      },
    });
    module._compile(output.outputText, filename);
  };
}

const { scoreValue, normalizeCaseResult, normalizeRun, normalizeRunDetail, normalizeEvent } = require('../src/api.ts');
const { ResultsPage } = require('../src/pages.tsx');

test('case grades require a finite value in 0..1 (never auto-convert percentages)', () => {
  for (const score of [0, 0.25, 1, '0.5']) {
    assert.equal(normalizeCaseResult({ test_id: 'R01', score }).score, Number(score));
  }
  for (const score of [-1, -0.01, 1.01, 2, 100, 101, '2', 'garbage', Infinity, NaN]) {
    assert.equal(scoreValue(score), undefined, `Invalid case grade ${String(score)}`);
    assert.equal(normalizeCaseResult({ test_id: 'R01', score }).score, undefined);
    assert.equal(normalizeCaseResult({ test_id: 'R01', grade: { score } }).score, undefined);
  }
  assert.equal(normalizeCaseResult({ test_id: 'R01', score: null }).score, undefined);
});

test('backend capability and category percentages reject values outside 0..100', () => {
  for (const [percent, expected] of [[0, 0], [1, 0.01], [40, 0.4], [100, 1]]) {
    assert.equal(normalizeRun({ id: 'percentage', summary: { capability_score: percent } }).score, expected);
  }
  for (const percent of [-1, 100.01, 101, Infinity, NaN, '101', 'invalid']) {
    assert.equal(normalizeRun({ id: 'percentage', summary: { capability_score: percent } }).score, undefined);
    assert.equal(normalizeEvent('run_completed', { summary: { capability_score: percent } }).score, undefined);
  }
  assert.deepEqual(normalizeRun({
    id: 'categories', summary: { categories: {
      reasoning: { score: 100 }, programming: { score: 1 },
      debugging: { score: 101 }, agentic: { score: -1 },
    } },
  }).categoryScores, { reasoning: 1, programming: 0.01 });
});

test('legacy overall_score percentages survive without accepting out-of-range data', () => {
  assert.equal(normalizeRun({ id: 'legacy', overall_score: 80 }).score, 0.8);
  assert.equal(normalizeRun({ id: 'legacy', summary: { overall_score: 95 } }).score, 0.95);
  assert.equal(normalizeRun({ id: 'legacy', overall_score: 1 }).score, 1); // Existing fractional legacy behavior.
  assert.equal(normalizeRun({ id: 'legacy', overall_score: 100 }).score, 1);
  assert.equal(normalizeRun({ id: 'legacy', overall_score: 101 }).score, undefined);
  assert.equal(normalizeRun({ id: 'strict', score: 80 }).score, undefined);
  assert.equal(normalizeEvent('run_completed', { overall_score: 80 }).score, 0.8);
  assert.equal(normalizeEvent('run_completed', { score: 80 }).score, undefined);
});

test('Results SSR labels invalid case grades, never displays their fabricated percentage', () => {
  const detail = normalizeRunDetail({
    id: 'fixture-run', name: 'Grade integrity', status: 'completed',
    summary: { capability_score: 101 },
    results: [
      { id: 'bad-grade', test_id: 'R01', category: 'reasoning', score: 2, status: 'graded' },
      { id: 'valid-grade', test_id: 'R02', category: 'reasoning', score: 1, status: 'graded' },
    ],
  });
  assert.equal(detail.score, undefined);
  assert.equal(detail.results[0].score, undefined);
  assert.equal(detail.results[1].score, 1);
  const html = renderToStaticMarkup(React.createElement(ResultsPage, {
    runs: [detail], tests: [], selectedRunId: detail.id, selectedRun: detail,
    loading: false, detailLoading: false, onSelect: () => {}, onNavigate: () => {},
  }));
  assert.match(html, /Invalid grade/);
  assert.match(html, /R01/);
  assert.match(html, /R02/);
  assert.doesNotMatch(html, /2%/);
});
