// VeriText AI – main UI logic (vanilla JS, no build step).
(function () {
  "use strict";
  const CFG = window.VERITEXT_CONFIG;
  const API = window.VeriTextAPI;
  const LV = window.VeriLevels;

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    for (const k in attrs || {}) {
      if (k === "class") el.className = attrs[k];
      else if (k === "style") el.style.cssText = attrs[k];
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), attrs[k]);
      else el.setAttribute(k, attrs[k]);
    }
    children.flat(Infinity).forEach((c) => {
      if (c === null || c === undefined || c === false) return;
      el.appendChild(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
    });
    return el;
  }

  const level = (ai) => (ai >= LV.ai ? "ai" : ai <= LV.human ? "human" : "mixed");
  const countWords = (t) => (t.trim() ? t.trim().split(/\s+/).length : 0);
  const fmtBytes = (b) => (b < 1024 ? b + " B" : b < 1048576 ? (b / 1024).toFixed(1) + " KB" : (b / 1048576).toFixed(1) + " MB");

  let toastTimer;
  function toast(msg) {
    const t = $("#toast");
    t.textContent = msg; t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => (t.hidden = true), 3200);
  }

  function showBanner(el, msg) { el.textContent = msg; el.hidden = false; }
  function hideBanner(el) { el.hidden = true; el.textContent = ""; }

  function saveBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = h("a", { href: url, download: filename });
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }

  // ------------------------------------------------------------------ theme
  $("#themeToggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("veritext-theme", next); } catch (_) {}
  });

  // ----------------------------------------------------------------- router
  const PAGES = ["home", "detector", "how-it-works", "about", "contact", "history"];
  function route() {
    const hash = (location.hash.replace(/^#\/?/, "") || "home").split("?")[0];
    const page = PAGES.includes(hash) ? hash : "home";
    $$(".page").forEach((p) => {
      const show = p.dataset.page === page;
      p.hidden = !show;
      if (show) { p.style.animation = "none"; void p.offsetWidth; p.style.animation = ""; }
    });
    $$("[data-nav]").forEach((a) => a.classList.toggle("active", a.dataset.nav === page));
    $("#navLinks").classList.remove("open");
    $("#burger").setAttribute("aria-expanded", "false");
    window.scrollTo({ top: 0 });
    if (page === "history") loadHistory();
    if (page === "detector") refreshHealth();
  }
  window.addEventListener("hashchange", route);
  $("#burger").addEventListener("click", () => {
    const open = $("#navLinks").classList.toggle("open");
    $("#burger").setAttribute("aria-expanded", String(open));
  });

  // ---------------------------------------------------------- backend status
  let healthTimer;
  async function refreshHealth() {
    const pill = $("#modelStatus"), label = $("span", pill), banner = $("#backendBanner");
    clearTimeout(healthTimer);
    try {
      const hh = await API.health();
      pill.className = "status-pill " + (hh.model_status === "ready" ? "ready" : hh.model_status === "error" ? "error" : "loading");
      if (hh.model_status === "ready") {
        label.textContent = "Model ready"; hideBanner(banner);
      } else if (hh.model_status === "error") {
        label.textContent = "Model error";
        showBanner(banner, "The AI model could not be loaded: " + (hh.model_error || "unknown error") + " Fix the problem and restart the backend (or analyze again to retry).");
      } else {
        label.textContent = hh.model_status === "loading" ? "Model loading…" : "Model idle";
        showBanner(banner, "The AI model is " + (hh.model_status === "loading" ? "loading (the first run downloads it, which can take a few minutes)" : "not loaded yet") + ". You can still submit text; analysis starts once it is ready.");
        healthTimer = setTimeout(refreshHealth, 4000);
      }
    } catch (err) {
      pill.className = "status-pill error"; label.textContent = "Backend offline";
      showBanner(banner, err.message);
      healthTimer = setTimeout(refreshHealth, 8000);
    }
  }

  // ----------------------------------------------------------------- editor
  const textInput = $("#textInput");
  let selectedFile = null;
  let lastResult = null;

  function updateCounters() {
    $("#wordCount").textContent = countWords(textInput.value).toLocaleString();
    $("#charCount").textContent = textInput.value.length.toLocaleString();
  }
  textInput.addEventListener("input", () => {
    updateCounters();
    if (selectedFile && textInput.value.trim()) removeFile();
    hideBanner($("#errorBanner"));
  });

  $("#maxMb").textContent = CFG.MAX_FILE_MB;

  $("#pasteBtn").addEventListener("click", async () => {
    try {
      const text = await navigator.clipboard.readText();
      if (!text) return toast("Clipboard is empty.");
      if (selectedFile) removeFile();
      textInput.value = text; updateCounters(); textInput.focus();
    } catch (_) {
      textInput.focus();
      toast("Clipboard access was blocked — press Ctrl+V (or ⌘V) to paste.");
    }
  });

  $("#clearBtn").addEventListener("click", () => {
    textInput.value = ""; removeFile(); updateCounters();
    hideBanner($("#errorBanner")); $("#results").hidden = true; lastResult = null;
    textInput.focus();
  });

  $("#uploadBtn").addEventListener("click", () => $("#fileInput").click());
  $("#fileInput").addEventListener("change", (e) => { if (e.target.files[0]) setFile(e.target.files[0]); e.target.value = ""; });
  $("#removeFile").addEventListener("click", removeFile);

  function setFile(file) {
    const err = $("#errorBanner");
    hideBanner(err);
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    if (!["pdf", "docx", "txt"].includes(ext)) return showBanner(err, "Unsupported file type. Please choose a PDF, DOCX or TXT file.");
    if (file.size === 0) return showBanner(err, "That file is empty.");
    if (file.size > CFG.MAX_FILE_MB * 1048576) return showBanner(err, `File is too large. The maximum size is ${CFG.MAX_FILE_MB} MB.`);
    selectedFile = file;
    textInput.value = ""; updateCounters();
    textInput.placeholder = "A document is selected. Click “Analyze Text” to extract and analyze it (or type here to switch back to pasted text).";
    $("#fileName").textContent = file.name;
    $("#fileSize").textContent = fmtBytes(file.size);
    $("#fileChip").hidden = false;
  }
  function removeFile() {
    selectedFile = null;
    $("#fileChip").hidden = true;
    textInput.placeholder = "Paste or type the text you want to analyze… (at least 10 words; 50+ recommended for a more reliable estimate)";
  }

  const dz = $("#dropzone");
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("dragging"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("dragging"); }));
  dz.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); });

  // ---------------------------------------------------------------- analyze
  function setLoading(on, fileMode) {
    $("#loading").hidden = !on;
    $("#analyzeBtn").disabled = on;
    $("#loadingTitle").textContent = fileMode ? "Extracting text and analyzing…" : "Analyzing…";
    if (on) $("#results").hidden = true;
  }

  $("#analyzeBtn").addEventListener("click", async () => {
    const err = $("#errorBanner");
    hideBanner(err);
    const text = textInput.value;

    if (!selectedFile) {
      if (!text.trim()) return showBanner(err, "Please paste some text or upload a document to analyze.");
      const words = countWords(text);
      if (words < CFG.MIN_WORDS) return showBanner(err, `The text is too short. Please enter at least ${CFG.MIN_WORDS} words (you have ${words}).`);
      if (text.length > CFG.MAX_CHARS) return showBanner(err, `The text is too long. The limit is ${CFG.MAX_CHARS.toLocaleString()} characters.`);
    }

    setLoading(true, !!selectedFile);
    try {
      const result = selectedFile ? await API.analyzeFile(selectedFile) : await API.analyzeText(text);
      lastResult = result;
      renderResults(result);
      refreshHealth();
    } catch (e) {
      showBanner(err, e.message);
      refreshHealth();
    } finally {
      setLoading(false);
    }
  });

  // ---------------------------------------------------------------- results
  function setBar(id, pct) { requestAnimationFrame(() => requestAnimationFrame(() => ($(id).style.width = pct + "%"))); }

  function renderResults(r) {
    const p = r.prediction, st = r.statistics;
    $("#results").hidden = false;

    const badge = $("#verdictBadge");
    const lv = p.classification === "Likely AI-generated" ? "ai" : p.classification === "Likely human-written" ? "human" : "mixed";
    badge.textContent = p.classification;
    badge.className = "badge " + lv;

    window.VeriCharts.donut($("#donut"), p.ai_probability, p.human_probability);
    $("#aiPct").textContent = p.ai_probability.toFixed(1) + "%";
    $("#humanPct").textContent = p.human_probability.toFixed(1) + "%";
    $("#confPct").textContent = p.confidence.toFixed(1) + "%";
    $("#confLevel").textContent = `Certainty level: ${p.confidence_level} — how decisively the model favours one class (not accuracy).`;
    ["#aiBar", "#humanBar", "#confBar"].forEach((id) => ($(id).style.width = "0%"));
    setBar("#aiBar", p.ai_probability); setBar("#humanBar", p.human_probability); setBar("#confBar", p.confidence);
    $("#aggInfo").textContent = `Model: ${r.detector.name} · ${p.chunks_analyzed} chunk(s) · aggregation: ${p.aggregation}.`;

    $("#resultMeta").textContent = `${r.document.filename || "Pasted text"} · analyzed ${new Date(r.analyzed_at).toLocaleString()}`;
    $("#summaryText").textContent = r.summary;

    const warn = $("#warnings");
    if (r.warnings && r.warnings.length) {
      warn.replaceChildren(h("b", {}, "Notes"), h("ul", {}, r.warnings.map((w) => h("li", {}, w))));
      warn.hidden = false;
    } else warn.hidden = true;

    const stats = [
      ["Total words", st.total_words.toLocaleString()],
      ["Total characters", st.total_characters.toLocaleString()],
      ["Total sentences", st.total_sentences.toLocaleString()],
      ["Avg. sentence length", st.average_sentence_length + " words"],
      ["Paragraphs", st.paragraph_count.toLocaleString()],
    ];
    $("#statsGrid").replaceChildren(...stats.map(([label, val]) => h("div", { class: "stat" }, h("b", {}, val), h("span", {}, label))));

    renderSentences(r.sentence_analysis);
    $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  let activeFilter = "all", activeView = "list", currentSentences = [];

  function renderSentences(sentences) {
    currentSentences = sentences;
    activeFilter = "all"; activeView = "list";
    $$(".chip", $("#filters")).forEach((c) => c.classList.toggle("active", c.dataset.filter === "all"));
    $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === "list"));
    window.VeriCharts.sentenceStrip($("#strip"), sentences, $("#stripTip"), (i) => {
      switchView("list");
      setFilter("all");
      const row = $("#s-" + i);
      if (row) { row.scrollIntoView({ behavior: "smooth", block: "center" }); row.classList.add("flash"); setTimeout(() => row.classList.remove("flash"), 1500); }
    });
    drawSentenceViews();
  }

  function drawSentenceViews() {
    const list = $("#sentenceList");
    const items = currentSentences.filter((s) => activeFilter === "all" || level(s.ai_probability) === activeFilter);
    list.replaceChildren(...(items.length ? items.map((s) => {
      const lv = level(s.ai_probability);
      return h("div", { class: "s-row " + lv, id: "s-" + s.index },
        h("span", { class: "s-idx" }, "#" + (s.index + 1)),
        h("span", { class: "s-text" }, s.sentence),
        h("div", { class: "s-meta" },
          h("div", {}, h("b", {}, s.ai_probability.toFixed(1) + "% AI"), " · " + s.human_probability.toFixed(1) + "% human"),
          h("div", { class: "bar" }, h("div", { class: "bar-fill " + (lv === "human" ? "fill-human" : "fill-ai"), style: `width:${s.ai_probability}%` })),
          h("span", {}, s.classification, !s.reliable ? h("span", { class: "low" }, " · low reliability (short)") : null)));
    }) : [h("p", { class: "muted" }, "No sentences match this filter.")]));

    // highlighted text view
    const wrap = $("#sentenceText");
    const byPara = new Map();
    currentSentences.forEach((s) => { if (!byPara.has(s.paragraph_index)) byPara.set(s.paragraph_index, []); byPara.get(s.paragraph_index).push(s); });
    wrap.replaceChildren(...Array.from(byPara.values()).map((group) =>
      h("p", {}, group.map((s) => {
        const lv = level(s.ai_probability);
        const color = lv === "ai" ? "var(--ai)" : lv === "human" ? "var(--human)" : "var(--mixed)";
        const alpha = lv === "ai" ? 20 + ((s.ai_probability - LV.ai) / (100 - LV.ai)) * 35
          : lv === "human" ? 18 + ((LV.human - s.ai_probability) / LV.human) * 30 : 20;
        return [h("span", { class: "hl", style: `background:color-mix(in srgb, ${color} ${alpha.toFixed(0)}%, transparent)`,
          title: `${s.ai_probability.toFixed(1)}% AI — ${s.classification}` }, s.sentence), " "];
      }))));
  }

  function setFilter(f) {
    activeFilter = f;
    $$(".chip", $("#filters")).forEach((c) => c.classList.toggle("active", c.dataset.filter === f));
    drawSentenceViews();
  }
  function switchView(v) {
    activeView = v;
    $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === v));
    $("#sentenceList").hidden = v !== "list";
    $("#filters").hidden = v !== "list";
    $("#sentenceText").hidden = v !== "text";
  }
  $$(".chip", $("#filters")).forEach((c) => c.addEventListener("click", () => setFilter(c.dataset.filter)));
  $$(".tab").forEach((t) => t.addEventListener("click", () => switchView(t.dataset.view)));

  $("#reportBtn").addEventListener("click", async () => {
    if (!lastResult) return;
    const btn = $("#reportBtn");
    btn.disabled = true;
    try {
      saveBlob(await API.downloadReport(lastResult), `veritext-report-${lastResult.analysis_id || "analysis"}.pdf`);
    } catch (e) { toast(e.message); } finally { btn.disabled = false; }
  });

  // ---------------------------------------------------------------- history
  async function loadHistory() {
    const body = $("#historyBody"), err = $("#historyError");
    hideBanner(err);
    try {
      const data = await API.history();
      body.replaceChildren(...data.records.map((r) => {
        const lv = r.classification === "Likely AI-generated" ? "ai" : r.classification === "Likely human-written" ? "human" : "mixed";
        return h("tr", {},
          h("td", {}, new Date(r.analyzed_at).toLocaleString()),
          h("td", {}, r.document_name || "Pasted text"),
          h("td", {}, h("span", { class: "badge " + lv }, r.classification)),
          h("td", {}, r.ai_probability.toFixed(1) + "%"),
          h("td", {}, r.human_probability.toFixed(1) + "%"),
          h("td", {}, r.word_count.toLocaleString()),
          h("td", { class: "right" }, h("span", { class: "row-actions" },
            h("button", { class: "btn btn-ghost btn-sm", type: "button", onclick: async () => {
              try { saveBlob(await API.historyReport(r.analysis_id), `veritext-report-${r.analysis_id}.pdf`); } catch (e) { toast(e.message); }
            } }, "View report"),
            h("button", { class: "btn btn-ghost btn-sm btn-danger", type: "button", onclick: async () => {
              if (!confirm("Delete this history entry?")) return;
              try { await API.deleteHistory(r.analysis_id); loadHistory(); } catch (e) { toast(e.message); }
            } }, "Delete"))));
      }));
      $("#historyEmpty").hidden = data.records.length > 0;
      $("#historyTable").hidden = data.records.length === 0;
    } catch (e) {
      showBanner(err, e.message);
    }
  }
  $("#clearHistory").addEventListener("click", async () => {
    if (!confirm("Delete ALL analysis history? This cannot be undone.")) return;
    try { await API.clearHistory(); toast("History deleted."); loadHistory(); } catch (e) { toast(e.message); }
  });

  // ---------------------------------------------------------------- contact
  $("#contactForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const name = $("#cName").value.trim(), email = $("#cEmail").value.trim(), msg = $("#cMsg").value.trim();
    const err = $("#contactError");
    hideBanner(err);
    if (!name || !msg) return showBanner(err, "Please enter your name and a message.");
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) return showBanner(err, "Please enter a valid email address.");
    const subject = encodeURIComponent("VeriText AI feedback from " + name);
    const body = encodeURIComponent(msg + "\n\n— " + name + " (" + email + ")");
    window.location.href = `mailto:${CFG.CONTACT_EMAIL}?subject=${subject}&body=${body}`;
  });

  // ------------------------------------------------------------------- init
  $("#year").textContent = new Date().getFullYear();
  updateCounters();
  route();
  refreshHealth();
})();
