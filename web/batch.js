/* Bounded CSV demo. Pure rendering/export helpers are also exercised in Node. */
(function (root) {
  "use strict";
  const MAX_CSV_BYTES = 1024 * 1024;

  function csvCell(value) {
    let text = value == null ? "" : String(value);
    if (/^[\t\r\n]|^\s*[=+\-@]/u.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"', '""') + '"';
  }

  function resultCsv(data) {
    const header = ["row_index", "text", "status", "label_id", "label_vi", "confidence", "model_id", "model_version", "error_code", "error_reason"];
    const rows = data.results.map(row => {
      const result = row.result;
      return [row.row_index, row.text, row.status, result?.prediction.label_id,
        result?.prediction.label_vi, result?.prediction.confidence,
        result?.model_id || data.model_id, result?.lineage.model_version,
        row.error?.code, row.error?.reason];
    });
    return "\uFEFF" + [header, ...rows].map(row => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
  }

  function renderBatch(data, doc) {
    const body = doc.getElementById("batchRows");
    body.replaceChildren();
    for (const row of data.results) {
      const tr = doc.createElement("tr");
      const result = row.result;
      const values = [row.row_index, row.text ?? "", result?.prediction.label_vi ?? "—",
        result ? (result.prediction.confidence * 100).toFixed(1) + "%" : "—",
        result?.lineage.model_version ?? "—", row.error?.reason ?? "OK"];
      for (const value of values) {
        const cell = doc.createElement("td");
        cell.textContent = String(value);
        tr.append(cell);
      }
      body.append(tr);
    }
    doc.getElementById("batchSummary").textContent = data.results.length
      ? `${data.row_count} dòng · ${data.success_count} thành công · ${data.error_count} lỗi`
      : "Không có kết quả.";
    doc.getElementById("batchResults").hidden = false;
    doc.getElementById("batchExport").disabled = !data.results.length;
  }

  function errorMessage(payload) {
    const detail = payload?.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return detail.map(item => item.msg).join("; ");
    return detail?.reason || detail?.code || "Không thể xử lý CSV. Vui lòng thử lại.";
  }

  function mount(options) {
    const doc = options.document;
    const form = doc.getElementById("batchForm");
    const fileInput = doc.getElementById("csvFile");
    const submitButton = doc.getElementById("batchSubmit");
    const exportButton = doc.getElementById("batchExport");
    const status = doc.getElementById("batchStatus");
    const error = doc.getElementById("batchError");
    const select = doc.getElementById("modelSelect");
    let busy = false;
    let result = null;

    function clearResults() {
      result = null;
      exportButton.disabled = true;
      doc.getElementById("batchRows").replaceChildren();
      doc.getElementById("batchSummary").textContent = "";
      doc.getElementById("batchResults").hidden = true;
    }

    function refreshAvailability() {
      const model = options.getSelectedModel();
      submitButton.disabled = busy || !model?.available || !fileInput.files?.length;
      fileInput.disabled = busy;
      select.disabled = busy;
      form.setAttribute("aria-busy", String(busy));
      if (!busy && result && result.model_id !== model?.model_id) clearResults();
      if (!busy && !model?.available) {
        status.textContent = model?.unavailable_reason || "Chưa có mô hình sẵn sàng. Hãy kiểm tra tài nguyên local.";
      } else if (!busy && !result) {
        status.textContent = "Chọn CSV để bắt đầu (tối đa 100 dòng, 1 MiB).";
      }
    }

    async function submit(event) {
      event.preventDefault();
      if (busy) return;
      clearResults();
      error.textContent = "";
      status.textContent = "";
      const model = options.getSelectedModel();
      if (!model?.available) {
        error.textContent = model?.unavailable_reason || "Không có mô hình sẵn sàng.";
        refreshAvailability();
        return;
      }
      const file = fileInput.files?.[0];
      if (!file) {
        error.textContent = "Hãy chọn file CSV có cột text.";
        return;
      }
      if (file.size > MAX_CSV_BYTES) {
        error.textContent = "File vượt giới hạn 1 MiB.";
        return;
      }
      busy = true;
      refreshAvailability();
      status.textContent = "Đang xử lý CSV…";
      try {
        const payload = new options.FormData();
        payload.append("file", file);
        payload.append("model_id", model.model_id);
        const response = await options.fetch("/predict/batch/csv", {method: "POST", body: payload});
        const data = await response.json();
        if (!response.ok) throw new Error(errorMessage(data));
        result = data;
        renderBatch(data, doc);
        status.textContent = data.results.length ? "Đã xử lý xong. Có thể tải kết quả bên dưới." : "CSV không có kết quả.";
      } catch (failure) {
        clearResults();
        status.textContent = "";
        error.textContent = failure.message || "Lỗi kết nối khi xử lý CSV.";
      } finally {
        busy = false;
        refreshAvailability();
      }
    }

    function download() {
      if (!result?.results.length || busy) return;
      const blob = new options.Blob([resultCsv(result)], {type: "text/csv;charset=utf-8"});
      const url = options.URL.createObjectURL(blob);
      const link = doc.createElement("a");
      link.href = url;
      link.download = "sentiment-results.csv";
      doc.body.append(link);
      link.click();
      link.remove();
      options.setTimeout(() => options.URL.revokeObjectURL(url), 0);
    }

    form.addEventListener("submit", submit);
    fileInput.addEventListener("change", () => {
      clearResults();
      error.textContent = "";
      status.textContent = "";
      refreshAvailability();
    });
    exportButton.addEventListener("click", download);
    refreshAvailability();
    return {submit, download, refreshAvailability};
  }

  const api = {csvCell, resultCsv, renderBatch, errorMessage, mount};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.BatchDemo = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
