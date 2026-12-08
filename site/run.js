// Controller for run.html: reads the form, runs the simulator in a web worker, renders the report.
(function () {
  "use strict";

  // Labels follow the README and the explorer. The balanced policy of the standard set runs with
  // the package's own weight, 1. The weight the registered tests chose, 16, is a policy of its own
  // here, as it is on the command line: radix-affinity-balanced@16.
  const POLICIES = [
    { name: "round-robin", label: "round-robin", standard: true },
    { name: "least-loaded", label: "least-loaded", standard: true },
    { name: "power-of-two", label: "power of two choices", standard: true },
    { name: "consistent-hash-prefix", label: "consistent hash on the prefix", standard: true },
    { name: "radix-affinity", label: "pure prefix-affinity", standard: true },
    { name: "radix-affinity-balanced", label: "prefix-affinity, load weight 1", standard: true },
    { name: "session-sticky", label: "session-sticky", standard: true },
    { name: "radix-affinity-balanced@16", label: "balanced prefix-affinity (load\u00a0weight\u00a016)",
      standard: false },
    { name: "lmetric", label: "LMetric, ported", standard: false },
    { name: "smetric-local", label: "SMetric's session rule, ported", standard: false },
  ];
  const STAGES = {
    sweep: "Simulating",
    spread: "Sizing on each calibration repeat",
    edge: "Checking the margin to saturation",
  };

  // Generated traffic above this size would freeze the tab for many minutes.
  const MAX_REQUESTS = 20000;
  const $ = (id) => document.getElementById(id);
  let worker = null;
  let lastResult = null;
  let startedAt = 0;
  let activeSettings = null;

  function init() {
    $("policies").innerHTML = POLICIES.map((p) =>
      `<label class="check"><input type="checkbox" id="policy-${p.name}"${p.standard ? " checked" : ""}> ` +
      `${p.label}</label>`).join("");
    document.querySelectorAll('input[name="traffic"], input[name="profile"]')
      .forEach((input) => input.addEventListener("change", syncChoices));
    $("form").addEventListener("submit", (event) => { event.preventDefault(); start(); });
    $("cancel").addEventListener("click", cancel);
    $("copy-command").addEventListener("click", copyCommand);
    $("download-json").addEventListener("click", () =>
      download("kvsim-report.json", lastResult.report_json, "application/json"));
    $("download-md").addEventListener("click", () =>
      download("kvsim-report.md", lastResult.markdown, "text/markdown"));
    syncChoices();
  }

  function choice(name) {
    return document.querySelector(`input[name="${name}"]:checked`).value;
  }

  function syncChoices() {
    const fromFile = choice("traffic") === "file";
    $("generate-fields").hidden = fromFile;
    $("file-fields").hidden = !fromFile;
    $("file-hint").hidden = !fromFile;
    $("profile-field").hidden = choice("profile") !== "file";
  }

  function number(id) {
    const value = $(id).value.trim();
    return value === "" ? null : Number(value);
  }

  function readSettings() {
    const traffic = choice("traffic") === "file"
      ? { source: "file", format: $("trace-format").value }
      : {
        source: "generate", sessions: number("sessions"), turns: number("turns"),
        rate: number("rate"), sharing: number("sharing"), system_prompts: number("system-prompts"),
        seed: number("seed"),
      };
    const chosen = POLICIES.filter((p) => $(`policy-${p.name}`).checked).map((p) => p.name);
    const standard = POLICIES.filter((p) => p.standard).map((p) => p.name);
    const allStandard = chosen.length === standard.length && standard.every((n) => chosen.includes(n));
    return {
      traffic,
      profile: { source: choice("profile") },
      policies: allStandard ? "all" : chosen.join(","),
      replicas: $("replicas").value.trim(),
      seeds: number("seeds"),
      ttft_slo_ms: number("ttft"),
      tpot_slo_ms: number("tpot"),
      gpu_price_per_hour_usd: number("price"),
      edge_check: $("edge").checked,
      spread: $("spread").checked,
    };
  }

  // Every field is checked here, in the page's own words, before Python sees it. An empty or
  // mistyped number would otherwise come back as a Python message, or crash the result view.
  function validate(settings) {
    const is = (v) => typeof v === "number" && Number.isFinite(v);
    const whole = (v, least, most = Infinity) => Number.isInteger(v) && v >= least && v <= most;
    const t = settings.traffic;
    if (t.source === "file") {
      if (!$("trace-file").files.length) return "Choose a log file, or switch to generated traffic.";
    } else {
      if (!whole(t.sessions, 1)) return "Sessions must be a whole number of at least 1.";
      if (!whole(t.turns, 1)) return "Turns per session must be a whole number of at least 1.";
      if (t.sessions * t.turns > MAX_REQUESTS) {
        return `You asked for ${(t.sessions * t.turns).toLocaleString()} requests ` +
          `(${t.sessions.toLocaleString()} sessions × ${t.turns.toLocaleString()} turns). This page runs at most ` +
          `${MAX_REQUESTS.toLocaleString()}. For more, install the package and use the command line.`;
      }
      if (!is(t.rate) || t.rate <= 0) return "New sessions per second must be a number above 0.";
      if (!is(t.sharing) || t.sharing < 0 || t.sharing > 0.95) {
        return "Shared system prompt must be a number from 0 to 0.95.";
      }
      if (!whole(t.system_prompts, 1, 100)) return "Distinct system prompts must be a whole number from 1 to 100.";
      if (!whole(t.seed, 0)) return "Random seed must be a whole number of at least 0.";
    }
    if (settings.profile.source === "file" && !$("profile-file").files.length) {
      return "Choose a profile file, or use the measured T4.";
    }
    const price = settings.gpu_price_per_hour_usd;
    if (price !== null && (!is(price) || price <= 0)) return "Price per GPU-hour must be a number above 0, or empty.";
    if (!is(settings.ttft_slo_ms) || settings.ttft_slo_ms <= 0) {
      return "Time to first token must be a number of milliseconds above 0.";
    }
    if (!is(settings.tpot_slo_ms) || settings.tpot_slo_ms < 0) {
      return "Time per output token must be 0 or more milliseconds. 0 sizes on the first token alone.";
    }
    if (!settings.replicas) return "Replica counts must be a range such as 1-8, or a list such as 1,2,4.";
    if (!whole(settings.seeds, 1, 10)) return "Seeds per configuration must be a whole number from 1 to 10.";
    if (!settings.policies) return "Choose at least one routing policy.";
    return null;
  }

  function start() {
    const settings = readSettings();
    const problem = validate(settings);
    showError(problem);
    $("results").hidden = true;  // the last answer was for other settings
    if (problem) {
      setStatus("");
      return;
    }
    activeSettings = settings;
    setRunning(true);
    startedAt = performance.now();
    worker = worker || createWorker();
    worker.postMessage({
      settings,
      traceFile: settings.traffic.source === "file" ? $("trace-file").files[0] : null,
      profileFile: settings.profile.source === "file" ? $("profile-file").files[0] : null,
    });
  }

  function createWorker() {
    const w = new Worker("worker.js");
    w.addEventListener("message", (event) => handleMessage(event.data));
    w.addEventListener("error", (event) => {
      finish();
      setStatus("");
      showError(`The simulator could not start: ${event.message || "unknown error"}.`);
      worker = null;
    });
    return w;
  }

  function handleMessage(message) {
    if (message.type === "status") {
      setStatus(message.text);
    } else if (message.type === "progress") {
      const bar = $("progress");
      bar.hidden = false;
      bar.max = Math.max(message.total, 1);
      bar.value = message.done;
      setStatus(`${STAGES[message.stage] || message.stage}: ${message.done} of ${message.total} runs`);
    } else if (message.type === "result") {
      finish();
      lastResult = message.result;
      setStatus(`Finished in ${elapsed()}.`);
      renderResult(message.result, activeSettings);
    } else if (message.type === "error") {
      finish();
      setStatus("");  // the error box says why the run stopped
      showError(message.message);
    }
  }

  function cancel() {
    if (worker) worker.terminate();
    worker = null;
    finish();
    setStatus("Cancelled. The next run reloads Python, which your browser has cached.");
  }

  function setRunning(running) {
    $("run").disabled = running;
    $("cancel").hidden = !running;
    $("progress").hidden = !running;
    $("progress").value = 0;
    if (running) setStatus("Starting…");
  }

  function finish() {
    setRunning(false);
  }

  function setStatus(text) {
    $("status").textContent = text;
  }

  function showError(text) {
    $("error").hidden = !text;
    $("error").textContent = text || "";
  }

  function elapsed() {
    const seconds = Math.round((performance.now() - startedAt) / 1000);
    return seconds < 60 ? `${seconds} s` : `${Math.floor(seconds / 60)} min ${seconds % 60} s`;
  }

  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    })[c]);
  }

  // The package writes its notes for Markdown too: show `code` as code, the rest as plain text.
  function prose(text) {
    return escapeHtml(text).replace(/`([^`]+)`/g, "<code>$1</code>");
  }

  // Continue a long command on the next line with a backslash, as a shell reads it. The text
  // comes from Python's shlex.join, so a space outside quotes ends an argument, and a line is
  // only broken there, before a flag. Joining the lines again gives the same command.
  const COMMAND_WIDTH = 96;
  function continued(line) {
    const parts = [];
    let start = 0, single = false, double = false;
    for (let i = 0; i < line.length; i++) {
      const c = line[i];
      if (c === "'" && !double) single = !single;
      else if (c === '"' && !single) double = !double;
      else if (c === " " && !single && !double && line.startsWith("--", i + 1)) {
        parts.push(line.slice(start, i));
        start = i + 1;
      }
    }
    parts.push(line.slice(start));
    const rows = [];
    let row = parts[0];
    for (const part of parts.slice(1)) {
      if (row.length + 1 + part.length > COMMAND_WIDTH) {
        rows.push(row);
        row = "  " + part;
      } else {
        row += " " + part;
      }
    }
    rows.push(row);
    const text = rows.join(" \\\n");
    return text.split(" \\\n  ").join(" ") === line ? text : line;
  }

  function copyCommand() {
    const say = (text) => {
      $("copy-command").textContent = text;
      setTimeout(() => { $("copy-command").textContent = "Copy the commands"; }, 2000);
    };
    // Without clipboard access, select the text, so that the keyboard can copy it.
    const select = () => {
      const range = document.createRange();
      range.selectNodeContents($("command"));
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      say("Selected, copy it with the keyboard");
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText($("command").textContent).then(() => say("Copied"), select);
    } else {
      select();
    }
  }

  function labelOf(name) {
    const policy = POLICIES.find((p) => p.name === name);
    return policy ? policy.label : name;
  }

  function replicas(n) {
    return `${n} replica${n === 1 ? "" : "s"}`;
  }

  function rupees(value) {
    return value === null || value === undefined ? "—" : `₹${value.toFixed(2)}`;
  }

  function milliseconds(value) {
    if (value === null || value === undefined) return "—";
    return value >= 10000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value).toLocaleString()} ms`;
  }

  function renderResult(result, settings) {
    const report = result.report;
    const rec = report.recommendation;
    const chosen = rec.recommended;
    const swept = Math.max(...report.points.map((p) => p.n_replicas));
    $("results").hidden = false;

    // Policies that hold the target on the same replica count as the package's pick. The same
    // fleet costs the same per hour, so a tie names them all and no winner. The pick is the cheapest.
    const tied = new Set(chosen && chosen.meets_slo ? rec.tied_with || [] : []);
    if (tied.size) {
      const names = [...new Set(report.points.map((p) => p.policy))]
        .filter((name) => name === chosen.policy || tied.has(name))
        .map((name) => escapeHtml(labelOf(name)));
      // Equal costs (one replica routes every policy the same way) need no word about a gap.
      const costs = report.points
        .filter((p) => p.n_replicas === chosen.n_replicas && (p.policy === chosen.policy || tied.has(p.policy)))
        .map((p) => p.inr_per_1k_requests).filter((v) => v !== null && v !== undefined);
      const same = costs.length > 0 && Math.max(...costs) - Math.min(...costs) < 0.005;
      $("answer").innerHTML = `<strong>${replicas(chosen.n_replicas)}</strong> ` +
        `${chosen.n_replicas === 1 ? "is" : "are"} enough, with any of these policies: ` +
        `${names.join(" · ")}. ` + (same
          ? `They all cost ${rupees(chosen.inr_per_1k_requests)} per 1,000 requests that met the target. `
          : `The cheapest costs ${rupees(chosen.inr_per_1k_requests)} per 1,000 requests that met ` +
            `the target. The same fleet costs the same per hour. The small rupee gap between them ` +
            `comes from each run: how many requests met the target and how long the run took to ` +
            `finish. `) +
        // On one replica every policy routes the same way, so nothing in the table differs.
        (chosen.n_replicas > 1 ? "The table shows how they differ in latency and hit rate." : "");
    } else if (chosen && chosen.meets_slo) {
      // With a per-token limit, that limit is part of the answer, so the banner shows both.
      const perToken = settings.tpot_slo_ms > 0 ? `, p95 per token ${milliseconds(chosen.p95_tpot_ms)}` : "";
      $("answer").innerHTML = `Use <strong>${escapeHtml(labelOf(chosen.policy))}</strong> on ` +
        `<strong>${replicas(chosen.n_replicas)}</strong>: ${rupees(chosen.inr_per_1k_requests)} per ` +
        `1,000 requests that met the target, p95 first token ${milliseconds(chosen.p95_ttft_ms)}` +
        `${perToken}.`;
    } else if (chosen) {
      // The package shows the configuration closest to both limits, not the lowest first token.
      const perToken = settings.tpot_slo_ms > 0 && chosen.p95_tpot_ms != null
        ? `, p95 per token ${milliseconds(chosen.p95_tpot_ms)}` : "";
      $("answer").innerHTML = `No configuration meets the target on up to ${replicas(swept)}. ` +
        `The closest is ${escapeHtml(labelOf(chosen.policy))} on ` +
        `${replicas(chosen.n_replicas)}: p95 first token ${milliseconds(chosen.p95_ttft_ms)}` +
        `${perToken}. Try more replicas, a lighter load, or a looser target.`;
    } else {
      $("answer").textContent = "No configuration could be simulated.";
    }

    let info = result.notes.filter((n) => !n.warning).map((n) => n.text);
    // The fields of a log matter when it is the user's. Generated traffic has the page's own.
    if (settings.traffic.source === "generate") info = info.filter((text) => !text.startsWith("Fields read"));
    if (tied.size) {
      // The banner states the tie. The package's other notes are about its pick.
      // A cost gap to round-robin says as little when round-robin is one of the tied.
      info = info.filter((text) => !text.startsWith("tied on replicas with") &&
        !(text.startsWith("vs round-robin") && tied.has("round-robin")));
      info.unshift(`The notes below are for ${labelOf(chosen.policy)}, the cheapest of them.`);
    }
    const cautions = result.notes.filter((n) => n.warning).map((n) => n.text);
    if (settings.profile.source === "shipped") {
      cautions.push("Every figure is for a Tesla T4 serving Qwen3-4B. For your hardware, run " +
        "`kvsim calibrate` against your vLLM server and load the profile it writes.");
    } else if (settings.gpu_price_per_hour_usd === null) {
      cautions.push("Rupee figures use the T4's price. Enter your GPU's price per hour for your costs.");
    }
    if (report.replica_spread_note) cautions.push(report.replica_spread_note);
    $("notes").innerHTML = info.map((n) => `<p class="muted">${prose(n)}</p>`).join("") +
      (cautions.length
        ? `<div class="note caveats">${cautions.map((n) => `<p>${prose(n)}</p>`).join("")}</div>`
        : "");

    $("summary").innerHTML = summaryTable(report.points, chosen, swept, tied);
    $("target").textContent = targetSentence(settings, result.cost);
    $("spread-section").innerHTML = spreadTable(report.replica_spread);
    $("table").innerHTML = fullTable(report.points, chosen, tied);
    $("command").textContent = result.command.split("\n").map(continued).join("\n");
    $("results").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // `cost` is the package's own cost model, read by the worker: its dollar rate and default price.
  function targetSentence(settings, cost) {
    const parts = [`p95 time to first token at most ${settings.ttft_slo_ms.toLocaleString()} ms`];
    if (settings.tpot_slo_ms > 0) {
      parts.push(`p95 time per output token at most ${settings.tpot_slo_ms.toLocaleString()} ms`);
    }
    // A configuration holds only if every seed holds, while the tables show means over the seeds.
    const each = settings.seeds > 1
      ? `, in each of the ${settings.seeds} seeds. The values shown are means over the seeds, so a ` +
        "mean under the limit can still miss"
      : "";
    let costs = "Costs are rupees per 1,000 requests that met the target";
    if (cost) {
      const price = settings.gpu_price_per_hour_usd ?? cost.price_per_hour_usd;
      costs += `, for a GPU at $${price} an hour and ₹${cost.usd_to_inr} a dollar`;
    }
    // The notes under the answer come from the package and call the target the SLO.
    return `Target (SLO): ${parts.join(" and ")}${each}. ${costs}.`;
  }

  function summaryTable(points, chosen, swept, tied) {
    const byPolicy = new Map();
    for (const p of points) {
      if (!byPolicy.has(p.policy)) byPolicy.set(p.policy, null);
      const best = byPolicy.get(p.policy);
      if (p.meets_slo && (!best || p.n_replicas < best.n_replicas)) byPolicy.set(p.policy, p);
    }
    let rows = "<thead><tr><th>Policy</th><th class=\"num\">Replicas</th><th class=\"num\">₹ per 1k</th>" +
      "<th class=\"num\">p95 first token</th><th class=\"num\">p95 per token</th>" +
      "<th class=\"num opt\">Hit rate</th></tr></thead><tbody>";
    for (const [policy, best] of byPolicy) {
      const isChosen = chosen && best && chosen.n_replicas === best.n_replicas &&
        (chosen.policy === policy || tied.has(policy));
      rows += `<tr${isChosen ? " class=\"chosen\"" : ""}><td>${escapeHtml(labelOf(policy))}</td>`;
      rows += best
        ? `<td class="num">${best.n_replicas}</td><td class="num">${rupees(best.inr_per_1k_requests)}</td>` +
          `<td class="num">${milliseconds(best.p95_ttft_ms)}</td>` +
          `<td class="num">${milliseconds(best.p95_tpot_ms)}</td><td class="num opt">${best.hit_rate.toFixed(3)}</td>`
        : `<td class="num">more than ${swept}</td><td class="num">—</td><td class="num">—</td>` +
          "<td class=\"num\">—</td><td class=\"num opt\">—</td>";
      rows += "</tr>";
    }
    return rows + "</tbody>";
  }

  function fullTable(points, chosen, tied) {
    let rows = "<thead><tr><th>Policy</th><th class=\"num\">Replicas</th><th class=\"num\">Hit rate</th>" +
      "<th class=\"num opt\">p50 first token</th><th class=\"num\">p95 first token</th>" +
      "<th class=\"num\">p95 per token</th><th class=\"num\">₹ per 1k</th><th class=\"num\">Imbalance</th>" +
      "<th>Meets target</th></tr></thead><tbody>";
    for (const p of points) {
      const isChosen = chosen && chosen.n_replicas === p.n_replicas &&
        (chosen.policy === p.policy || tied.has(p.policy));
      rows += `<tr${isChosen ? " class=\"chosen\"" : ""}><td>${escapeHtml(labelOf(p.policy))}</td>` +
        `<td class="num">${p.n_replicas}</td><td class="num">${p.hit_rate.toFixed(3)}</td>` +
        `<td class="num opt">${milliseconds(p.p50_ttft_ms)}</td><td class="num">${milliseconds(p.p95_ttft_ms)}</td>` +
        `<td class="num">${milliseconds(p.p95_tpot_ms)}</td><td class="num">${rupees(p.inr_per_1k_requests)}</td>` +
        `<td class="num">${p.load_imbalance.toFixed(2)}</td>` +
        `<td>${p.meets_slo ? '<span class="ok">yes</span>' : '<span class="no">no</span>'}</td></tr>`;
    }
    return rows + "</tbody>";
  }

  function spreadTable(spread) {
    if (!spread || !spread.replicas) return "";
    const count = (n) => (n === null ? `more than ${spread.swept_up_to}` : String(n));
    let html = "<h2>How firm the replica counts are</h2>" +
      `<p>The calibration measured every timing cell ${spread.repeats} times. Sizing on each repeat ` +
      "alone gives:</p><div class=\"scroll\"><table><thead><tr><th>Policy</th>" +
      "<th class=\"num\">All repeats</th><th>Each repeat alone</th></tr></thead><tbody>";
    for (const [policy, row] of Object.entries(spread.replicas)) {
      html += `<tr><td>${escapeHtml(labelOf(policy))}</td><td class="num">${count(row.pooled)}</td>` +
        `<td>${row.repeats.map(count).join(" · ")}</td></tr>`;
    }
    return html + "</tbody></table></div>";
  }

  function download(filename, text, type) {
    const url = URL.createObjectURL(new Blob([text], { type }));
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  init();
})();
