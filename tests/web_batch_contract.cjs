// Execute the actual browser controller and export code with a small DOM/transport double.
const assert = require('node:assert/strict');
const {mount, resultCsv, renderBatch, errorMessage} = require('../web/batch.js');
class Element {
  constructor(tag = '') { this.tag = tag; this.children = []; this.style = {}; this.events = {}; this.files = []; this.disabled = false; this.hidden = false; this.textContent = ''; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; }
  addEventListener(name, callback) { this.events[name] = callback; }
  setAttribute(name, value) { this[name] = value; }
  click() { this.clicked = true; }
  remove() { this.removed = true; }
  set innerHTML(value) { throw new Error('User result content must not be assigned as HTML'); }
}
const hostile = '<img src=x onerror="globalThis.injected=true">';
const successful = {row_index: 0, text: hostile, status: 'ok', error: null,
  result: {model_id: 'logreg', lineage: {model_version: 'fixture-v1'}, prediction: {label_id: 0, label_vi: 'Tiêu cực', confidence: .4}}};
const bad = {row_index: 1, text: '', status: 'error', result: null, error: {code: 'empty_text', reason: 'Text must not be blank'}};
const result = {model_id: 'logreg', row_count: 2, success_count: 1, error_count: 1, results: [successful, bad]};

function fixture() {
  const elements = {};
  const doc = {body: new Element('body'), getElementById: id => elements[id] ||= new Element(), createElement: tag => new Element(tag)};
  let model = {model_id: 'logreg', available: true};
  const requests = [], blobs = [], revoked = [];
  let responder = async () => ({ok: true, json: async () => structuredClone(result)});
  class Form { constructor() { this.values = []; } append(...values) { this.values.push(values); } }
  class Blob { constructor(parts, options) { this.parts = parts; this.options = options; blobs.push(this); } }
  const controller = mount({document: doc, getSelectedModel: () => model,
    FormData: Form, Blob, URL: {createObjectURL: () => 'blob:fixture', revokeObjectURL: url => revoked.push(url)},
    setTimeout: callback => callback(), fetch: async (url, options) => { requests.push({url, options}); return responder(); }});
  return {doc, elements, controller, requests, blobs, revoked,
    select: file => { doc.getElementById('csvFile').files = file ? [file] : []; doc.getElementById('csvFile').events.change(); },
    setModel: value => { model = value; controller.refreshAvailability(); }, setResponder: value => { responder = value; }};
}
const event = {preventDefault() {}};

async function main() {
  const f = fixture();
  assert.equal(f.doc.getElementById('batchSubmit').disabled, true);
  const file = {name: 'feedback.csv', size: 20};
  f.select(file);
  assert.equal(f.doc.getElementById('batchSubmit').disabled, false);
  assert(!f.doc.getElementById('batchStatus').textContent.includes('Chưa có mô hình'));
  await f.controller.submit(event);
  assert.equal(f.requests[0].url, '/predict/batch/csv');
  assert.deepEqual(f.requests[0].options.body.values, [['file', file], ['model_id', 'logreg']]);
  const rows = f.doc.getElementById('batchRows').children;
  assert.equal(rows.length, 2);
  assert.equal(rows[0].children[1].textContent, hostile);
  assert.equal(rows[0].children[1].children.length, 0);
  assert.equal(rows[1].children[5].textContent, 'Text must not be blank');
  assert.equal(f.doc.getElementById('batchExport').disabled, false);
  f.controller.download();
  assert(f.blobs[0].parts[0].startsWith('\uFEFF"row_index"'));
  assert(f.blobs[0].parts[0].includes('fixture-v1'));
  assert.equal(f.doc.body.children[0].download, 'sentiment-results.csv');
  assert.deepEqual(f.revoked, ['blob:fixture']);
  f.setModel({model_id: 'linear_svm', available: true});
  assert.equal(f.doc.getElementById('batchExport').disabled, true);

  // Formula neutralization and quote/newline preservation affect export only.
  const originals = ['=1+1', ' +cmd', '\t@SUM(A1)', '-2', '\rtext', 'say "hi",\nViệt'];
  const exportData = {model_id: 'logreg', results: originals.map((text, row_index) => ({...successful, text, row_index}))};
  const exported = resultCsv(exportData);
  assert(exported.includes('"\'=1+1"'));
  assert(exported.includes('"\' +cmd"'));
  assert(exported.includes('"\'\t@SUM(A1)"'));
  assert(exported.includes('"\'-2"'));
  assert(exported.includes('"say ""hi"",\nViệt"'));
  assert.deepEqual(exportData.results.map(row => row.text), originals);

  const empty = fixture();
  await empty.controller.submit(event);
  assert.equal(empty.requests.length, 0);
  assert(empty.doc.getElementById('batchError').textContent.includes('chọn file'));
  empty.select({name: 'big.csv', size: 1024 * 1024 + 1});
  await empty.controller.submit(event);
  assert.equal(empty.requests.length, 0);
  assert(empty.doc.getElementById('batchError').textContent.includes('1 MiB'));
  empty.setModel({model_id: 'phobert_weighted', available: false, unavailable_reason: 'missing local weights'});
  await empty.controller.submit(event);
  assert.equal(empty.requests.length, 0);
  assert.equal(empty.doc.getElementById('batchError').textContent, 'missing local weights');

  // A real pending promise exercises duplicate submission blocking and busy state.
  const pending = fixture(); pending.select(file);
  let resolve;
  pending.setResponder(() => new Promise(done => resolve = done));
  const first = pending.controller.submit(event);
  assert.equal(pending.doc.getElementById('batchForm')['aria-busy'], 'true');
  assert.equal(pending.doc.getElementById('batchSubmit').disabled, true);
  await pending.controller.submit(event);
  assert.equal(pending.requests.length, 1);
  resolve({ok: true, json: async () => structuredClone(result)});
  await first;
  assert.equal(pending.doc.getElementById('batchForm')['aria-busy'], 'false');
  assert.equal(pending.doc.getElementById('batchSubmit').disabled, false);

  // File changes and failures must remove old exports/results.
  pending.select(file);
  assert.equal(pending.doc.getElementById('batchExport').disabled, true);
  pending.setResponder(async () => ({ok: false, json: async () => ({detail: {reason: 'CSV limit is 100 data records'}})}));
  await pending.controller.submit(event);
  assert.equal(pending.doc.getElementById('batchError').textContent, 'CSV limit is 100 data records');
  assert.equal(pending.doc.getElementById('batchResults').hidden, true);
  pending.setResponder(async () => { throw new Error('fixture network error'); });
  await pending.controller.submit(event);
  assert.equal(pending.doc.getElementById('batchError').textContent, 'fixture network error');
  pending.setResponder(async () => ({ok: true, json: async () => ({model_id: 'logreg', row_count: 0, success_count: 0, error_count: 0, results: []})}));
  await pending.controller.submit(event);
  assert.equal(pending.doc.getElementById('batchExport').disabled, true);
  assert(pending.doc.getElementById('batchStatus').textContent.includes('không có kết quả'));
  assert.equal(errorMessage({detail: [{msg: 'invalid file'}]}), 'invalid file');
}
main().catch(error => { console.error(error); process.exitCode = 1; });
