const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const crypto = require('node:crypto');
const zlib = require('node:zlib');

const read = name => fs.readFileSync(path.join(__dirname, '..', name), 'utf8');
const html = read('index.html');
const model = JSON.parse(html.split('<div id="weights" hidden style="display:none">')[1].split('</div>')[0]);
// Exercise the actual scoring and CSV functions before their DOM bindings.
const source = html.split('<script>')[1].split("const root = document.getElementById('checker');")[0];
const api = vm.runInNewContext(source + 'return {makeScorer, analyze, parseCSV, reportRows, csvText};})()', {}, {timeout: 2000});
const scorer = api.makeScorer(model);
const check = text => api.analyze(text, scorer, 'Single');

test('the portable notebook includes an exact copy of the credited dataset', () => {
  const csv = read('data/youtoxic_english_1000.csv');
  const cell = JSON.parse(read('Toxic-Comment-Checker.ipynb')).cells[0].source.join('');
  const encoded = cell.split('CORPUS_GZ = """')[1].split('"""')[0];
  assert.equal(zlib.gunzipSync(Buffer.from(encoded, 'base64')).toString('utf8'), csv);
  assert.equal(crypto.createHash('sha256').update(csv).digest('hex'), '3baf46876ef323115a0c8c91e28b82f0c61bb6e9eb72011ef7f726a6f706ef62');
});
test('the reference model scores both classes and handles unseen input', () => {
  const harsh = check('You are an idiot and I hate you');
  assert.equal(harsh.label, 'Toxic');
  assert.equal((100 * harsh.score).toFixed(2), '72.32');
  assert.ok(harsh.suggestion);
  assert.equal(check('Thank you for your help!').label, 'Non-Toxic');
  assert.equal(check('the and or').label, 'Unscored');
});
test('the batch example reproduces all nine fields in the expected report', () => {
  const [, ...rows] = api.parseCSV(read('examples/bulk-input.csv'));
  const results = rows.map((r, i) => api.analyze(r[0], scorer, 'CSV', i+1));
  const actual = api.parseCSV(api.csvText(api.reportRows(results)));
  assert.deepEqual(actual, api.parseCSV(read('examples/bulk-results.csv')));
});
test('quoted commas survive CSV parsing and invalid columns are rejected', () => {
  assert.equal(api.parseCSV('Text,ID\n"Thanks, everyone",1')[1][0], 'Thanks, everyone');
  assert.throws(() => api.parseCSV('Text,ID\nhello'), /different column counts/);
});
test('wrong model formats and missing feature weights are rejected', () => {
  assert.throws(() => api.makeScorer({...model, format: 'invalid'}), /Invalid model/);
  assert.throws(() => api.makeScorer({...model, idf: model.idf.slice(1)}), /Invalid model/);
});
