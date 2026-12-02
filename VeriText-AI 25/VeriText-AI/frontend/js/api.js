// Thin API client for the VeriText AI backend.
(function () {
  const base = () => window.VERITEXT_CONFIG.API_BASE_URL.replace(/\/+$/, "");

  async function request(path, options = {}) {
    let res;
    try {
      res = await fetch(base() + path, options);
    } catch (err) {
      throw new Error(
        "Cannot reach the VeriText backend at " + base() +
        ". Make sure the FastAPI server is running (uvicorn app.main:app)."
      );
    }
    if (!res.ok) {
      let message = "Request failed (" + res.status + ").";
      try {
        const body = await res.json();
        if (body && body.error && body.error.message) message = body.error.message;
      } catch (_) { /* non-JSON error body */ }
      const e = new Error(message);
      e.status = res.status;
      throw e;
    }
    return res;
  }

  const json = (method, body) => ({
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  window.VeriTextAPI = {
    async health(load = false) {
      return (await request("/api/health" + (load ? "?load=true" : ""))).json();
    },
    async analyzeText(text, filename) {
      return (await request("/api/analyze/text", json("POST", { text, filename: filename || null }))).json();
    },
    async analyzeFile(file) {
      const form = new FormData();
      form.append("file", file);
      return (await request("/api/analyze/file", { method: "POST", body: form })).json();
    },
    async downloadReport(result) {
      return (await request("/api/report", json("POST", result))).blob();
    },
    async history() {
      return (await request("/api/history")).json();
    },
    async historyReport(id) {
      return (await request("/api/history/" + encodeURIComponent(id) + "/report")).blob();
    },
    async deleteHistory(id) {
      return (await request("/api/history/" + encodeURIComponent(id), { method: "DELETE" })).json();
    },
    async clearHistory() {
      return (await request("/api/history", { method: "DELETE" })).json();
    },
  };
})();
