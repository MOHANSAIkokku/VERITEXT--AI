// Small dependency-free SVG/DOM charts driven by real analysis data.
(function () {
  const NS = "http://www.w3.org/2000/svg";

  function svgEl(name, attrs) {
    const el = document.createElementNS(NS, name);
    for (const k in attrs) el.setAttribute(k, attrs[k]);
    return el;
  }

  // Interactive donut: hover a segment to read its value in the centre.
  function donut(container, aiPct, humanPct) {
    container.innerHTML = "";
    const size = 220, r = 82, c = 2 * Math.PI * r;
    const svg = svgEl("svg", { viewBox: `0 0 ${size} ${size}`, class: "donut", role: "img",
      "aria-label": `AI probability ${aiPct}%, human probability ${humanPct}%` });
    svg.appendChild(svgEl("circle", { cx: size / 2, cy: size / 2, r, fill: "none", class: "donut-track", "stroke-width": 26 }));

    const segs = [
      { label: "AI-generated", value: aiPct, cls: "seg-ai", offset: 0 },
      { label: "Human-written", value: humanPct, cls: "seg-human", offset: aiPct },
    ];
    const centerValue = svgEl("text", { x: size / 2, y: size / 2 - 2, "text-anchor": "middle", class: "donut-value" });
    const centerLabel = svgEl("text", { x: size / 2, y: size / 2 + 22, "text-anchor": "middle", class: "donut-label" });
    const setCenter = (v, l) => { centerValue.textContent = v; centerLabel.textContent = l; };
    setCenter(aiPct.toFixed(1) + "%", "AI probability");

    segs.forEach((s) => {
      const len = (s.value / 100) * c;
      const circle = svgEl("circle", {
        cx: size / 2, cy: size / 2, r, fill: "none", class: "donut-seg " + s.cls, "stroke-width": 26,
        "stroke-dasharray": `0 ${c}`, "stroke-dashoffset": -((s.offset / 100) * c),
        transform: `rotate(-90 ${size / 2} ${size / 2})`, tabindex: "0",
      });
      svg.appendChild(circle);
      requestAnimationFrame(() => requestAnimationFrame(() => circle.setAttribute("stroke-dasharray", `${len} ${c - len}`)));
      const show = () => setCenter(s.value.toFixed(1) + "%", s.label);
      const reset = () => setCenter(aiPct.toFixed(1) + "%", "AI probability");
      circle.addEventListener("mouseenter", show);
      circle.addEventListener("focus", show);
      circle.addEventListener("mouseleave", reset);
      circle.addEventListener("blur", reset);
    });
    svg.appendChild(centerValue);
    svg.appendChild(centerLabel);
    container.appendChild(svg);
  }

  // Bar-per-sentence heat strip. Hover for text, click to jump to the sentence.
  function sentenceStrip(container, sentences, tooltip, onClick) {
    container.innerHTML = "";
    sentences.forEach((s, i) => {
      const bar = document.createElement("button");
      bar.type = "button";
      bar.className = "strip-bar " + (s.ai_probability >= window.VeriLevels.ai ? "is-ai"
        : s.ai_probability <= window.VeriLevels.human ? "is-human" : "is-mixed");
      bar.style.height = Math.max(8, s.ai_probability) + "%";
      bar.setAttribute("aria-label", `Sentence ${i + 1}: ${s.ai_probability}% AI`);
      bar.addEventListener("mouseenter", (e) => {
        const text = s.sentence.length > 140 ? s.sentence.slice(0, 137) + "..." : s.sentence;
        tooltip.textContent = `#${i + 1} · ${s.ai_probability.toFixed(1)}% AI — ${text}`;
        tooltip.hidden = false;
      });
      bar.addEventListener("mouseleave", () => { tooltip.hidden = true; });
      bar.addEventListener("click", () => onClick(i));
      container.appendChild(bar);
    });
  }

  window.VeriLevels = { ai: 60, human: 40 };   // matches backend defaults
  window.VeriCharts = { donut, sentenceStrip };
})();
