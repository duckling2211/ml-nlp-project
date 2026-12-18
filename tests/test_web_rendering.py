"""Exercise the actual result renderer with hostile feature text in a minimal DOM."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_explanation_feature_is_text_instead_of_html():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to execute the browser result renderer")
    source = Path("web/index.html").read_text(encoding="utf-8")
    source = source[source.index("    function renderResult(data) {"):source.index("    initModels();")]
    harness = r"""
const vm = require('node:vm');
const assert = require('node:assert/strict');
const feature = '<img src=x onerror="globalThis.injected=true">';
class Element {
  constructor() { this.children = []; this.style = {}; this.textContent = ''; }
  set innerHTML(value) { assert(!value.includes(feature)); this.html = value; }
  replaceChildren() { this.children = []; }
  append(...nodes) { this.children.push(...nodes); }
}
const elements = {};
const document = {getElementById: id => elements[id] ||= new Element(), createElement: () => new Element()};
const context = {document};
vm.createContext(context);
vm.runInContext(SOURCE, context);
context.renderResult({model_name: 'fixture', tau_neutral: .51, latency_ms: 1,
  prediction: {label_id: 0, label_vi: 'negative', confidence: .4, probabilities: {negative: .4, neutral: .45, positive: .15}},
  explanation: {score_space: 'fixture', contributions: [{feature, contribution: 1}]}});
const row = elements.xaiList.children[0];
assert.equal(row.children[0].textContent, feature);
assert.equal(row.children[0].children.length, 0);
assert.equal(context.injected, undefined);
context.renderResult({model_name: 'fixture', tau_neutral: .51, latency_ms: 1,
  prediction: {label_id: 0, label_vi: 'negative', confidence: .4, probabilities: {negative: .4, neutral: .45, positive: .15}},
  explanation: {score_space: 'fixture', contributions: []}});
assert.equal(elements.xaiList.children.length, 0);
"""
    import json
    result = subprocess.run([node, "-e", harness.replace("SOURCE", json.dumps(source))], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_batch_upload_preview_export_and_errors():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to execute the CSV demo controller")
    result = subprocess.run([node, str(Path("tests/web_batch_contract.cjs"))], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
