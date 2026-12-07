"use strict";
// One small vanilla app: hash routes, each page = render() + optional poll. All data text goes through esc().

const $ = (s, el = document) => el.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n, d = 2) => (n === null || n === undefined || Number.isNaN(+n)) ? "—" : (+n).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (n) => (n === null || n === undefined) ? "—" : fmt(n * 100, 0) + "%";
const sign = (n) => (+n > 0 ? "pos" : +n < 0 ? "neg" : "");
const dt = (t) => { if (!t) return "—"; const d = new Date(typeof t === "number" ? t * 1000 : t); return d.toLocaleString("en-GB", { year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }); };
const ago = (t) => { const s = Date.now() / 1000 - t; if (s < 3600) return Math.max(1, Math.round(s / 60)) + " دقيقة"; if (s < 86400) return Math.round(s / 3600) + " ساعة"; return Math.round(s / 86400) + " يوم"; };
const dur = (s) => { if (s == null) return "—"; s = Math.floor(s); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s % 60; return (h ? h + ":" : "") + String(m).padStart(h ? 2 : 1, "0") + ":" + String(x).padStart(2, "0"); };
const FIX_CMD = "./run_bot_mac.sh --terminal-only";

let routeGen = 0; // bumped on every page change: answers that arrive for an old page are dropped
async function api(url, body) {
  const gen = routeGen;
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(url, opt);
  const data = await r.json().catch(() => ({}));
  if (gen !== routeGen) throw Object.assign(new Error("stale"), { stale: true });
  if (!r.ok) { const e = new Error(data.error || ("HTTP " + r.status)); e.data = data; throw e; }
  return data;
}

function toast(msg, bad) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast" + (bad ? " bad" : ""); t.hidden = false;
  clearTimeout(toast.h); toast.h = setTimeout(() => (t.hidden = true), 4500);
}

function copyBox(cmd) {
  return `<div class="copy"><code>${esc(cmd)}</code><button class="btn small" data-copy="${esc(cmd)}">انسخ</button></div>`;
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-copy]");
  if (b) navigator.clipboard.writeText(b.dataset.copy).then(() => toast("اتنسخ، الصقه في الـ Terminal"));
});

// ---------------------------------------------------------------- chart: one line, area under it, zero line

function lineChart(points, { h = 220, unit = "" } = {}) {
  if (!points || points.length < 2) return `<div class="empty"><div class="muted">مفيش نقط كفاية للرسم</div></div>`;
  const W = 760, H = h, pl = 8, pr = 58, pt = 14, pb = 26;
  const vs = points.map((p) => p.v), lo = Math.min(0, ...vs), hi = Math.max(0, ...vs), span = hi - lo || 1;
  const x = (i) => pl + (i / (points.length - 1)) * (W - pl - pr);
  const y = (v) => pt + (1 - (v - lo) / span) * (H - pt - pb);
  const line = points.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.v).toFixed(1)}`).join("");
  const last = vs[vs.length - 1], col = last >= 0 ? "var(--jade)" : "var(--red)";
  const id = "g" + Math.random().toString(36).slice(2, 8);
  const ticks = [hi, (hi + lo) / 2, lo].map((v) => `<text class="ax" x="${W - pr + 8}" y="${y(v) + 3.5}">${fmt(v, Math.abs(span) < 10 ? 2 : 0)}${unit}</text>`).join("");
  const lab = (i, anchor) => `<text class="ax" x="${x(i)}" y="${H - 6}" text-anchor="${anchor}">${esc(String(points[i].t).slice(0, 10))}</text>`;
  return `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="منحنى الرصيد">
    <defs><linearGradient id="${id}" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="${col}" stop-opacity=".28"/><stop offset="1" stop-color="${col}" stop-opacity="0"/></linearGradient></defs>
    ${[hi, (hi + lo) / 2, lo].map((v) => `<line x1="${pl}" x2="${W - pr}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)" stroke-dasharray="2 4"/>`).join("")}
    <line x1="${pl}" x2="${W - pr}" y1="${y(0)}" y2="${y(0)}" stroke="var(--line-2)"/>
    <path d="${line}L${x(points.length - 1)},${y(lo)}L${x(0)},${y(lo)}Z" fill="url(#${id})"/>
    <path d="${line}" fill="none" stroke="${col}" stroke-width="1.8" stroke-linejoin="round"/>
    <circle cx="${x(points.length - 1)}" cy="${y(last)}" r="3.5" fill="${col}"/>
    ${ticks}${lab(0, "start")}${lab(points.length - 1, "end")}
  </svg></div>`;
}

const kpi = (label, value, cls = "", small = "") => `<div class="kpi"><div class="l">${label}</div><div class="v ${cls}">${value}${small ? `<small>${small}</small>` : ""}</div></div>`;

// ---------------------------------------------------------------- MT5 bits shared by pages

const MODE = { 0: ["demo", "DEMO"], 1: ["contest", "CONTEST"], 2: ["real", "REAL"] };
let lastMt5 = null;
function setMt5Pill(m) {
  lastMt5 = m;
  const p = $("#mt5Pill");
  if (m && m.connected) { p.className = "pill ok"; p.textContent = `MT5 متوصل · ${MODE[m.trade_mode] ? MODE[m.trade_mode][1] : ""}`; }
  else { p.className = "pill bad"; p.textContent = "MT5 مش متوصل"; }
}
function mt5Down(m) {
  const why = { bridge: "الجسر (bridge) اللي بيوصّل الماك بـ MT5 مش شغال.", timeout: "الجسر شغال بس MT5 مبيردش. اتأكد إن الترمينال مفتوح وعامل login.", terminal: "الجسر شغال بس الترمينال مش داخل على حساب.", busy: "لسه بنستنى رد MT5 من المحاولة اللي فاتت." }[m && m.reason] || "";
  return `<div class="empty" style="text-align:right;padding:6px 0">
    <div class="big">MT5 مش متوصل</div><div class="muted">${why}</div>
    <div class="fix">شغّل الترمينال والجسر من الـ Terminal في فولدر المشروع:${copyBox(FIX_CMD)}
    <div class="muted" style="margin-top:8px;font-size:12.5px">أول مرة: اعمل login في MT5 على حساب Demo وفعّل Algo Trading. التفاصيل في <code>docs/MAC_SETUP.md</code></div></div>
    ${m && m.error ? `<div class="muted mono" style="font-size:11.5px;margin-top:8px;text-align:left">${esc(m.error)}</div>` : ""}</div>`;
}

// ---------------------------------------------------------------- pages

const pages = {};

pages.overview = {
  title: "الرئيسية", every: 10000,
  async render(el) {
    const o = await api("/api/overview");
    setMt5Pill(o.mt5); setBotDot(o.bot);
    const m = o.mt5;
    let acct;
    if (m.connected) {
      const [cls, label] = MODE[m.trade_mode] || ["demo", "?"];
      acct = `<div class="card"><h2>الحساب <span class="badge ${cls}">${label}</span><span class="sub mono">${esc(m.server)}</span></h2>
        <div class="hero"><div class="who">رقم الحساب<br><b>${esc(m.login)}</b></div><div class="who">الاسم<br><b style="font-family:var(--sans)">${esc(m.name)}</b></div><div class="who">الرافعة<br><b>1:${esc(m.leverage)}</b></div></div>
        ${m.trade_mode === 2 ? `<div class="fix" style="border-color:var(--red);color:var(--red)">ده حساب حقيقي بفلوس حقيقية. جرّب على Demo الأول لحد ما الباك تست يقول إن فيه ميزة.</div>` : ""}</div>
        <div class="kpis mt">${kpi("الرصيد", fmt(m.balance), "", m.currency)}${kpi("الـ Equity", fmt(m.equity), "", m.currency)}${kpi("المارجن", fmt(m.margin))}${kpi("المارجن الفاضي", fmt(m.margin_free))}${kpi("ربح/خسارة مفتوحة", fmt(m.profit), sign(m.profit))}</div>
        <div class="card mt"><h2>الصفقات المفتوحة <span class="sub">${m.positions.length}</span></h2>${positionsTable(m.positions)}</div>`;
    } else acct = `<div class="card">${mt5Down(m)}</div>`;

    const items = checklist(o);
    const done = items.filter((i) => i.s === "ok").length;
    el.innerHTML = `<div class="grid g2"><div>${acct}</div>
      <div class="grid" style="align-content:start">
        <div class="card"><h2>ابدأ من هنا <span class="sub">${done}/${items.length}</span></h2><ul class="check">${items.map((i) =>
          `<li><span class="st ${i.s}">${i.s === "ok" ? "✓" : i.s === "mid" ? "!" : "✕"}</span><div><div class="t">${i.t}</div><div class="d">${i.d}</div>${i.a || ""}</div></li>`).join("")}</ul></div>
        <div class="card"><h2>البوت</h2><div class="big-status"><div class="orb ${o.bot.running ? "live" : ""}"></div><div><b>${o.bot.running ? "شغال" : "واقف"}</b><span class="muted">${o.bot.running ? "بقاله " + dur(o.bot.uptime) : "مفيش بوت شغال من اللوحة"}</span></div><a class="btn small" style="margin-inline-start:auto" href="#bot">افتح صفحة البوت</a></div></div>
      </div></div>`;
  },
};

function checklist(o) {
  const m = o.mt5, bt = o.last_backtest;
  const fresh = o.newest_model && (Date.now() / 1000 - o.newest_model) < 30 * 86400;
  const btText = { edge: "فيه ميزة بعد المصاريف", maybe: "مفيش ميزة مؤكدة", none: "الموديل بيخسر بعد المصاريف", notrades: "مطلعش صفقات" };
  return [
    { t: "MT5 متوصل", s: m.connected ? "ok" : "no", d: m.connected ? "الجسر والترمينال شغالين" : "شغّل الترمينال والجسر:", a: m.connected ? "" : copyBox(FIX_CMD) },
    { t: "داخل على حساب Demo", s: !m.connected ? "no" : m.trade_mode === 2 ? "mid" : "ok",
      d: !m.connected ? "اعمل login في MT5 على حساب Demo (File ← Open an Account)" : m.trade_mode === 2 ? "إنت على حساب حقيقي. الأحسن تجرّب على Demo الأول." : "تمام، أي غلطة مش هتكلفك فلوس" },
    { t: "الموديل متدرب حديثًا", s: fresh ? "ok" : "mid", d: o.newest_model ? `آخر تدريب من ${ago(o.newest_model)}` : "مفيش موديل", a: fresh ? "" : `<a href="#models">درّب الموديل من CSV ←</a>` },
    { t: "الباك تست بيقول فيه ميزة", s: !bt ? "no" : bt.level === "edge" ? "ok" : "mid", d: bt ? `${esc(bt.symbol)}: ${btText[bt.level] || "خلص بخطأ"}` : "لسه معملتش باك تست", a: bt && bt.level === "edge" ? "" : `<a href="#backtest">شغّل باك تست ←</a>` },
    { t: "Grok متظبط", s: o.grok ? "ok" : "mid", d: o.grok ? "المراجعة اليومية شغالة" : "اختياري: حط <code>XAI_API_KEY</code> أو <code>GROK_WEBHOOK_URL</code> في ملف <code>.env</code>", a: o.grok ? "" : `<a href="#grok">إزاي ←</a>` },
  ];
}

function positionsTable(ps) {
  if (!ps.length) return `<div class="empty muted">مفيش صفقات مفتوحة دلوقتي</div>`;
  return `<div class="scroll"><table><thead><tr><th>الرمز</th><th>الاتجاه</th><th class="num">اللوت</th><th class="num">سعر الدخول</th><th class="num">السعر الحالي</th><th class="num">SL</th><th class="num">TP</th><th class="num">الربح</th></tr></thead><tbody>${ps.map((p) =>
    `<tr><td><b>${esc(p.symbol)}</b></td><td><span class="side-tag ${esc(p.type)}">${esc(p.type)}</span></td><td class="num mono">${fmt(p.volume)}</td><td class="num mono">${fmt(p.price_open, 5)}</td><td class="num mono">${fmt(p.price_current, 5)}</td><td class="num mono">${fmt(p.sl, 5)}</td><td class="num mono">${fmt(p.tp, 5)}</td><td class="num mono ${sign(p.profit)}">${fmt(p.profit)}</td></tr>`).join("")}</tbody></table></div>`;
}

function setBotDot(b) { $("#navBot").className = "dot" + (b && b.running ? " live" : ""); }

pages.bot = {
  title: "البوت", every: 3000,
  async render(el, first) {
    const [b, m] = await Promise.all([api("/api/bot?lines=300"), api("/api/mt5")]);
    setMt5Pill(m);
    setBotDot(b);
    const canStart = !b.running && m.connected;
    const real = m.connected && m.trade_mode === 2;
    const why = b.running ? "" : !m.connected ? `<div class="why">زرار التشغيل مقفول عشان MT5 مش متوصل. شغّل <code>${FIX_CMD}</code> الأول.</div>` : real ? `<div class="why">ده حساب حقيقي: هنطلب منك تكتب رقم الحساب قبل التشغيل.</div>` : "";
    const head = `<div class="card"><div class="row" style="align-items:center">
        <div class="big-status"><div class="orb ${b.running ? "live" : ""}"></div><div><b>${b.running ? "البوت شغال" : "البوت واقف"}</b>
        <span class="muted">${b.running ? `بقاله <span class="mono">${dur(b.uptime)}</span> · PID <span class="mono">${esc(b.pid)}</span>` : b.exit_code != null ? `آخر مرة وقف بكود <span class="mono">${esc(b.exit_code)}</span>` : "اضغط تشغيل عشان يبدأ يتداول"}</span></div></div>
        <div style="margin-inline-start:auto" class="row">
          ${m.connected ? `<span class="badge ${(MODE[m.trade_mode] || ["demo"])[0]}">${(MODE[m.trade_mode] || ["", "?"])[1]}</span>` : ""}
          ${b.running ? `<button class="btn danger" id="stop">إيقاف البوت</button>` : `<button class="btn primary" id="start" ${canStart ? "" : "disabled"}>تشغيل البوت</button>`}
        </div></div>${why}</div>`;
    if (first || !$("#botHead")) {
      el.innerHTML = `<div id="botHead"></div><div class="card mt"><h2>اللوج <span class="sub mono">logs/bot.log</span></h2><pre class="log" id="botLog"></pre></div>`;
    }
    $("#botHead").innerHTML = head;
    const log = $("#botLog"), atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    if (log.textContent !== b.log) { log.textContent = b.log; if (atEnd || first) log.scrollTop = log.scrollHeight; }
    const s = $("#start"), st = $("#stop");
    if (s) s.onclick = () => (real ? confirmReal(m) : startBot({}));
    if (st) st.onclick = async () => { st.disabled = true; try { await api("/api/bot/stop", {}); toast("البوت وقف"); } catch (e) { toast(e.message, true); } refresh(); };
  },
};

async function startBot(body) {
  try { await api("/api/bot/start", body); toast("البوت اشتغل"); closeModal(); }
  catch (e) { toast(e.message, true); }
  refresh();
}
function confirmReal(m) {
  const md = $("#modal");
  md.innerHTML = `<div class="box" role="dialog" aria-modal="true" aria-labelledby="mh"><h3 id="mh">تشغيل على حساب <span class="neg">حقيقي</span></h3>
    <div class="prose"><p>البوت هيفتح صفقات بفلوس حقيقية على الحساب <b class="mono">${esc(m.login)}</b> · <span class="mono">${esc(m.server)}</span>.</p><p>لو متأكد، اكتب رقم الحساب هنا:</p></div>
    <input id="cf" inputmode="numeric" autocomplete="off" placeholder="${esc(m.login)}" style="direction:ltr;font-family:var(--mono)">
    <div class="row"><button class="btn danger" id="cfGo" disabled>شغّل على الحساب الحقيقي</button><button class="btn" id="cfNo">إلغاء</button></div></div>`;
  md.hidden = false;
  const inp = $("#cf"), go = $("#cfGo");
  inp.focus();
  inp.oninput = () => (go.disabled = inp.value.trim() !== String(m.login));
  go.onclick = () => startBot({ confirm: inp.value.trim() });
  $("#cfNo").onclick = closeModal;
}
function closeModal() { $("#modal").hidden = true; $("#modal").innerHTML = ""; }
document.addEventListener("keydown", (e) => e.key === "Escape" && closeModal());

let tradeFilter = { symbol: "", direction: "" };
pages.trades = {
  title: "الصفقات",
  async render(el) {
    const q = new URLSearchParams(tradeFilter).toString();
    const d = await api("/api/trades?" + q), s = d.stats;
    if (!d.exists) { el.innerHTML = `<div class="card empty"><div class="big">مفيش سجل صفقات لسه</div><div>أول ما البوت يقفل صفقة هتظهر هنا (trading_history.csv).</div></div>`; return; }
    const group = (title, obj) => `<div class="card"><h2>${title}</h2>${obj && Object.keys(obj).length ? `<table><thead><tr><th></th><th class="num">صفقات</th><th class="num">نسبة الكسب</th><th class="num">الربح</th></tr></thead><tbody>${Object.entries(obj).map(([k, v]) =>
      `<tr><td>${esc(k)}</td><td class="num mono">${esc(v.trades)}</td><td class="num mono">${pct(v.win_rate)}</td><td class="num mono ${sign(v.pnl)}">${fmt(v.pnl)}</td></tr>`).join("")}</tbody></table>` : `<div class="muted">—</div>`}</div>`;
    el.innerHTML = `<div class="card"><div class="row" style="align-items:center">
        <label class="f" style="flex:0 0 200px">الرمز<select id="fs"><option value="">الكل</option>${d.symbols.map((x) => `<option ${x === tradeFilter.symbol ? "selected" : ""}>${esc(x)}</option>`).join("")}</select></label>
        <div><div class="muted" style="font-size:12.5px;margin-bottom:5px">الاتجاه</div><div class="seg" id="fd">${[["", "الكل"], ["BUY", "شراء"], ["SELL", "بيع"]].map(([v, l]) => `<button data-v="${v}" class="${v === tradeFilter.direction ? "on" : ""}">${l}</button>`).join("")}</div></div>
      </div></div>
      <div class="kpis mt">${kpi("عدد الصفقات", esc(s.trades || 0))}${kpi("نسبة الكسب", pct(s.win_rate))}${kpi("صافي الربح", fmt(s.pnl_total), sign(s.pnl_total))}${kpi("متوسط الكسب", fmt(s.avg_win), sign(s.avg_win))}${kpi("متوسط الخسارة", fmt(s.avg_loss), sign(s.avg_loss))}</div>
      <div class="card mt"><h2>منحنى الربح التراكمي</h2>${lineChart(d.equity)}</div>
      <div class="grid g2e mt">${group("حسب الرمز", s.by_symbol)}${group("حسب السيشن", s.by_session)}${group("حسب الاتجاه", s.by_direction)}${group("حسب سبب القفل", s.by_close_reason)}</div>
      <div class="card mt"><h2>كل الصفقات <span class="sub">آخر ${d.rows.length}</span></h2><div class="scroll"><table><thead><tr><th>اتقفلت</th><th>الرمز</th><th>الاتجاه</th><th class="num">اللوت</th><th class="num">دخول</th><th class="num">خروج</th><th class="num">الربح</th><th>السبب</th><th>السيشن</th></tr></thead><tbody>${d.rows.map((r) =>
        `<tr><td class="mono">${esc(r.close_time)}</td><td><b>${esc(r.symbol)}</b></td><td><span class="side-tag ${esc(r.direction)}">${esc(r.direction)}</span></td><td class="num mono">${fmt(r.volume)}</td><td class="num mono">${fmt(r.entry_price, 5)}</td><td class="num mono">${fmt(r.close_price, 5)}</td><td class="num mono ${sign(r.pnl)}">${fmt(r.pnl)}</td><td>${esc(r.close_reason)}</td><td>${esc(r.session)}</td></tr>`).join("")}</tbody></table></div></div>`;
    $("#fs").onchange = (e) => { tradeFilter.symbol = e.target.value; refresh(); };
    $("#fd").onclick = (e) => { const b = e.target.closest("button"); if (b) { tradeFilter.direction = b.dataset.v; refresh(); } };
  },
};

// ---------------------------------------------------------------- jobs (backtest, train, review)

function jobBox(j, label) {
  if (!j) return "";
  const st = j.status === "running" ? `<span class="spin"></span> شغال… <span class="mono">${dur(j.elapsed)}</span>` : j.status === "done" ? `<span class="pos">خلص ✓</span> في <span class="mono">${dur(j.elapsed)}</span>` : `<span class="neg">وقف بخطأ</span>`;
  return `<div class="card mt"><h2>${label} <span class="sub row" style="align-items:center;gap:8px">${st}</span></h2><pre class="log">${esc(j.output)}</pre></div>`;
}

const VERDICT = {
  edge: ["فيه ميزة (Edge)", "الموديل كسبان بعد المصاريف وأحسن من 95% من محاولات الدخول العشوائي. جرّبه على رمز تاني وفترة تانية قبل ما تخاطر بفلوس."],
  maybe: ["مفيش ميزة مؤكدة", "النتيجة موجبة، بس الدخول العشوائي بنفس طريقة الخروج بيجيب زيها. يعني المكسب من الحظ أو من الخروج، مش من الموديل."],
  none: ["مفيش ميزة", "الموديل بيخسر بعد الـ spread والعمولة. متشغلوش على فلوس حقيقية."],
  notrades: ["مطلعش صفقات", "الداتا مش كفاية لنافذة تدريب واحدة (محتاج أكتر من 22 ألف شمعة M5)، أو الموديل مكانش واثق كفاية في أي شمعة."],
  unknown: ["الباك تست وقف بخطأ", "شوف آخر سطور الـ output تحت."],
};

let selectedRun = null;
pages.backtest = {
  title: "الباك تست", every: 2000,
  async render(el, first) {
    const d = await api("/api/backtests"), j = d.job;
    const running = j && j.status === "running";
    if (!first && !running && pages.backtest.wasRunning === false) return; // nothing changed; don't wipe the form
    if (pages.backtest.wasRunning && !running && j) { selectedRun = j.id; }
    pages.backtest.wasRunning = !!running;
    const keep = first ? null : { csv: $("#bc")?.value, sym: $("#bs")?.value, spr: $("#bp")?.value };
    const run = d.runs.find((r) => r.id === selectedRun) || d.runs[0];
    el.innerHTML = `<div class="grid g2"><div>
        <div class="card"><h2>باك تست جديد <span class="sub">بياخد كام دقيقة</span></h2>
          <form class="row" id="bf">
            <label class="f">ملف الداتا (M5)<select id="bc">${d.csvs.map((c) => `<option>${esc(c)}</option>`).join("")}</select></label>
            <label class="f" style="flex:0 0 120px">الرمز<input id="bs" value="EURUSD" maxlength="12" style="direction:ltr"></label>
            <label class="f" style="flex:0 0 140px">الـ Spread<input id="bp" value="0.00012" inputmode="decimal" style="direction:ltr"></label>
            <button class="btn primary" ${running ? "disabled" : ""}>${running ? "شغال…" : "ابدأ"}</button>
          </form>
          <div class="muted" style="font-size:12.5px;margin-top:10px">الـ spread بوحدة السعر، مثلًا <code>0.00012</code> يعني 1.2 pip على EURUSD. الباك تست بيدرّب الموديل على الماضي بس، ويقارنه بدخول عشوائي بنفس الخروج.</div>
        </div>
        ${running ? jobBox(j, "الباك تست الحالي") : ""}
        ${run ? runView(run) : `<div class="card mt empty"><div class="big">لسه مفيش نتايج</div><div>اختار ملف واضغط ابدأ.</div></div>`}
        ${!running && j && j.status === "failed" ? jobBox(j, "آخر محاولة") : ""}
      </div>
      <div class="card" style="align-self:start"><h2>النتايج اللي فاتت <span class="sub">${d.runs.length}</span></h2>
        ${d.runs.length ? `<ul class="runs">${d.runs.map((r) => `<li data-id="${esc(r.id)}" class="${run && r.id === run.id ? "on" : ""}"><span class="pill ${r.level === "edge" ? "ok" : r.level === "maybe" ? "warn" : "bad"}">${esc((VERDICT[r.level] || VERDICT.unknown)[0])}</span><b>${esc(r.symbol)}</b><span class="when">${dt(r.created)}</span></li>`).join("")}</ul>` : `<div class="muted">—</div>`}
      </div></div>`;
    if (keep && keep.csv) { $("#bc").value = keep.csv; $("#bs").value = keep.sym; $("#bp").value = keep.spr; }
    $("#bc").onchange = (e) => { const m = e.target.value.match(/([A-Z]{6})/); if (m) $("#bs").value = m[1]; };
    if (first) $("#bc").onchange({ target: $("#bc") });
    $("#bf").onsubmit = async (e) => {
      e.preventDefault();
      try { const r = await api("/api/backtests", { csv: $("#bc").value, symbol: $("#bs").value.trim(), spread: parseFloat($("#bp").value) }); selectedRun = r.job; pages.backtest.wasRunning = true; toast("الباك تست بدأ"); refresh(); }
      catch (err) { toast(err.message, true); }
    };
    $(".runs")?.addEventListener("click", (e) => { const li = e.target.closest("li"); if (li) { selectedRun = li.dataset.id; pages.backtest.wasRunning = null; refresh(); } });
    if (run && run.ok) api(`/api/backtests/${run.id}/equity`).then((x) => { const c = $("#btEq"); if (c) c.innerHTML = lineChart(x.equity, { unit: "R" }); }).catch(() => {});
  },
};

function runView(r) {
  const [h, p] = VERDICT[r.level] || VERDICT.unknown;
  const m = (r.report && r.report.model) || {}, rnd = (r.report && r.report.random_entries) || {};
  return `<div class="verdict ${esc(r.level)} mt"><span class="muted" style="font-size:12.5px">الحكم · ${esc(r.symbol)} · ${esc(r.csv)} · spread <span class="mono">${esc(r.spread)}</span></span><b>${h}</b><span>${p}</span>${r.verdict ? `<span class="en">${esc(r.verdict)}</span>` : ""}</div>
    ${r.ok && m.trades ? `<div class="kpis mt">${kpi("الصفقات", esc(m.trades), "", `${esc(m.buys)} شراء · ${esc(m.sells)} بيع`)}${kpi("نسبة الكسب", pct(m.win_rate))}${kpi("المتوقع لكل صفقة", fmt(m.expectancy_R, 3), sign(m.expectancy_R), "R")}${kpi("Profit factor", fmt(m.profit_factor))}${kpi("إجمالي", fmt(m.total_R), sign(m.total_R), "R")}${kpi("أقصى هبوط", fmt(m.max_drawdown_R), "neg", "R")}${kpi("العشوائي p95", fmt(rnd.expectancy_R_p95, 3), "", "R")}</div>
    <div class="card mt"><h2>منحنى الـ R التراكمي <span class="sub mono">${esc((r.report.tested_from || "").slice(0, 10))} → ${esc((r.report.tested_to || "").slice(0, 10))}</span></h2><div id="btEq"><div class="empty"><span class="spin"></span></div></div></div>` : ""}`;
}

pages.models = {
  title: "الموديل", every: 2000,
  async render(el, first) {
    const d = await api("/api/models"), j = d.job, running = j && j.status === "running";
    if (!first && !running && !pages.models.wasRunning) return;
    pages.models.wasRunning = !!running;
    const keep = first ? null : { csv: $("#mc")?.value, sym: $("#ms")?.value };
    const by = {};
    d.models.forEach((m) => { (by[m.symbol] = by[m.symbol] || {})[m.family + "_" + m.part] = m; });
    const cell = (m) => m ? `<span class="mono">${dt(m.mtime)}</span>` : `<span class="muted">—</span>`;
    el.innerHTML = `<div class="grid g2"><div class="card"><h2>الموديلات في <code>artifacts/</code> <span class="sub">${d.models.length} ملف</span></h2>
        <div class="scroll"><table><thead><tr><th>الرمز</th><th>XGBoost (اتدرب)</th><th>Random Forest</th><th class="num">الحجم</th></tr></thead><tbody>${Object.keys(by).sort().map((s) => {
          const x = by[s], size = Object.values(x).reduce((a, m) => a + m.size, 0);
          const stale = x.xgb_model && Date.now() / 1000 - x.xgb_model.mtime > 30 * 86400;
          return `<tr><td><b>${esc(s === "generic" ? "عام" : s)}</b></td><td>${cell(x.xgb_model)} ${x.xgb_model ? `<span class="muted" style="font-size:12px">(${ago(x.xgb_model.mtime)})</span>` : ""} ${stale ? `<span class="pill warn">قديم</span>` : ""}</td><td>${cell(x.rf_model)}</td><td class="num mono">${fmt(size / 1024, 0)} KB</td></tr>`;
        }).join("")}</tbody></table></div>
        <div class="muted" style="font-size:12.5px;margin-top:10px">بنقرا تاريخ الملفات بس. ملفات <code>.joblib</code> مبنفتحهاش هنا لأن فتحها ممكن يشغّل كود.</div></div>
      <div><div class="card"><h2>درّب رمز من CSV</h2>
        <form class="row" id="mf"><label class="f">ملف الداتا<select id="mc">${d.csvs.map((c) => `<option>${esc(c)}</option>`).join("")}</select></label>
        <label class="f" style="flex:0 0 110px">الرمز<input id="ms" value="EURUSD" maxlength="12" style="direction:ltr"></label>
        <button class="btn primary" ${running ? "disabled" : ""}>${running ? "بيدرّب…" : "درّب"}</button></form>
        <div class="muted" style="font-size:12.5px;margin-top:10px">بيدرّب XGBoost على آخر 20 ألف شمعة بنفس طريقة الباك تست، وبيحفظه مكان الموديل القديم. البوت بياخده المرة الجاية اللي يشتغل فيها.</div></div>
        ${jobBox(j, "آخر تدريب")}</div></div>`;
    if (keep && keep.csv) { $("#mc").value = keep.csv; $("#ms").value = keep.sym; }
    $("#mc").onchange = (e) => { const m = e.target.value.match(/([A-Z]{6})/); if (m) $("#ms").value = m[1]; };
    $("#mf").onsubmit = async (e) => {
      e.preventDefault();
      if (!confirm(`هيتكتب موديل ${$("#ms").value} جديد مكان القديم. نكمل؟`)) return;
      try { await api("/api/train", { csv: $("#mc").value, symbol: $("#ms").value.trim() }); pages.models.wasRunning = true; toast("التدريب بدأ"); refresh(); }
      catch (err) { toast(err.message, true); }
    };
  },
};

pages.grok = {
  title: "Grok", every: 2000,
  async render(el, first) {
    const g = await api("/api/grok"), j = g.last, running = j && j.status === "running";
    if (!first && !running && !pages.grok.wasRunning) return;
    pages.grok.wasRunning = !!running;
    const chip = (ok, yes, no) => `<span class="pill ${ok ? "ok" : "bad"}">${ok ? yes : no}</span>`;
    el.innerHTML = `<div class="grid g2"><div>
      <div class="card"><h2>Grok بيعمل إيه في البوت؟</h2><div class="prose">
        <p><b>مكتب المخاطرة قبل كل صفقة:</b> قبل ما البوت يفتح صفقة جديدة بيسأل Grok: "الوقت ده مناسب نفتح فيه الرمز ده؟" وبيبعتله الأخبار المهمة اللي جاية. Grok يقدر <b>يمنع</b> الصفقة بس، عمره ما يفتح صفقة. ولو Grok واقع، الصفقة بتعدي عادي. محتاج <code>XAI_API_KEY</code>.</p>
        <p><b>مراجعة اليوم:</b> البوت بيحسب أرقام اليوم من سجل الصفقات، وGrok بيكتبها مراجعة قصيرة بالمصري، من غير ما يخترع أرقام.</p>
        <p>من غير مفتاح xAI، المراجعة ممكن تروح لـ Cursor Automation شغالة على Grok وهي اللي تبعتها على Telegram (<code>docs/GROK_CURSOR.md</code>). مكتب المخاطرة بيفضل مقفول في الحالة دي.</p></div></div>
      <div class="card mt"><h2>ابعت مراجعة اليوم</h2>
        <div class="row" style="align-items:center"><button class="btn primary" id="rv" ${running ? "disabled" : ""}>${running ? "بيكتب…" : "ابعت مراجعة اليوم"}</button>
        <span class="muted" style="font-size:13px">${g.xai ? "Grok هيكتبها وتظهر هنا (مش هتتبعت Telegram)." : g.webhook ? "هتروح للـ Cursor Automation وهي اللي تبعتها على Telegram." : "من غير Grok: هيطلع ملخص الأرقام بس."}</span></div></div>
      ${jobBox(j, "المراجعة")}</div>
      <div class="card" style="align-self:start"><h2>الحالة</h2><div class="kv">
        <div>مفتاح xAI <small class="mono">XAI_API_KEY</small></div><div>${chip(g.xai, "متحط", "مش متحط")}</div>
        <div>رابط الـ Automation <small class="mono">GROK_WEBHOOK_URL</small></div><div>${chip(g.webhook_url, "متحط", "مش متحط")}</div>
        <div>توكن الـ Automation <small class="mono">GROK_WEBHOOK_TOKEN</small></div><div>${chip(g.webhook_token, "متحط", "مش متحط")}</div>
        <div>Telegram</div><div>${chip(g.telegram, "متظبط", "مش متظبط")}</div></div>
        <div class="muted" style="font-size:12.5px;margin-top:12px">بتتحط في ملف <code>.env</code> في فولدر المشروع. اللوحة مبتعرضش القيم نفسها أبدًا.</div></div></div>`;
    $("#rv").onclick = async () => { try { await api("/api/review", { days: 1 }); pages.grok.wasRunning = true; refresh(); } catch (e) { toast(e.message, true); } };
  },
};

const LABELS = {
  risk: ["المخاطرة", { MICRO_ACCOUNT_MODE: "وضع الحساب الصغير", RISK_TIER_STRONG: "مخاطرة الإشارة القوية %", RISK_TIER_WEAK: "مخاطرة الإشارة الضعيفة %", MAX_GLOBAL_RISK_PCT: "أقصى مخاطرة مفتوحة %", MAX_DAILY_LOSS_PCT: "أقصى خسارة في اليوم %", MAX_CONCURRENT_TRADES: "أقصى صفقات في نفس الوقت", COOLDOWN_AFTER_LOSSES: "يستريح بعد خسارات ورا بعض" }],
  exits: ["الخروج (مضاعفات ATR)", { SL_ATR_MULT: "Stop loss", TP1_ATR_MULT: "الهدف الأول", TP2_ATR_MULT: "الهدف التاني", SYMBOL_ATR_OVERRIDES: "استثناءات لرموز", SMART_EXIT_ENABLED: "الخروج الذكي" }],
  signal: ["الإشارة", { PROB_THRESHOLD_BUY: "حد الشراء", PROB_THRESHOLD_SELL: "حد البيع", MIN_GLOBAL_SCORE: "أقل سكور", ENSEMBLE_ENABLED: "XGBoost + RF مع بعض" }],
  market: ["السوق", { SYMBOLS: "الرموز", TRADE_ONLY_IN_SESSIONS: "يتداول في السيشنات بس", NEWS_FILTER_ENABLED: "فلتر الأخبار" }],
  ai: ["Grok والتنبيهات", { AI_GUARD_ENABLED: "مكتب المخاطرة (Grok)", AI_GUARD_TTL_MIN: "يسأل Grok كل (دقيقة)", TELEGRAM_ENABLED: "تنبيهات Telegram" }],
};
const show = (v) => v === true ? `<span class="pos">شغال</span>` : v === false ? `<span class="muted">مقفول</span>` : Array.isArray(v) ? esc(v.join(", ")) : typeof v === "object" ? Object.entries(v).map(([k, x]) => `${esc(k)}: ${esc(Object.values(x).join("/"))}`).join("<br>") : esc(v);

pages.settings = {
  title: "الإعدادات",
  async render(el) {
    const s = await api("/api/settings");
    el.innerHTML = `<div class="muted" style="margin-bottom:14px">للقراية بس. القيم دي في <code>tradebot/config.py</code> والأسرار في <code>.env</code>. اللوحة بتقول بس إذا كان المفتاح متحط ولا لأ، عمرها ما تعرض قيمته.</div>
      <div class="grid g2e">${Object.entries(LABELS).map(([g, [title, keys]]) => `<div class="card"><h2>${title}</h2><div class="kv">${Object.entries(keys).map(([k, l]) =>
        `<div class="k">${l}<small>${k}</small></div><div>${show(s.config[g][k])}</div>`).join("")}</div></div>`).join("")}
      <div class="card"><h2>ملف .env <span class="sub">${s.env_file ? "موجود" : "مش موجود: انسخ .env.example"}</span></h2><div class="kv">${Object.entries(s.env).map(([k, v]) =>
        `<div class="k mono" style="font-size:13px">${esc(k)}</div><div><span class="pill ${v ? "ok" : "bad"}">${v ? "متحط" : "مش متحط"}</span></div>`).join("")}</div></div>
      <div class="card"><h2>المستندات</h2><div class="prose">${[["docs/START_HERE_AR.md", "ابدأ من هنا (عربي)"], ["docs/RESEARCH.md", "نتايج الأبحاث والاختبارات"], ["docs/RESEARCH2.md", "بحث فريم الساعة والاستراتيجيات الثابتة"], ["README.md", "نظرة عامة والأوامر"], ["docs/MAC_SETUP.md", "تشغيل MT5 على الماك"], ["docs/GROK_CURSOR.md", "Grok من غير مفتاح xAI"], ["docs/PROJECT_DOCUMENTATION.md", "شرح المشروع كله"]].map(([f, d]) =>
        `<p><a href="/docs/${f}" target="_blank" rel="noopener"><code>${f}</code></a> · ${d}</p>`).join("")}</div></div></div>`;
  },
};

// ---------------------------------------------------------------- router + chrome

let current = null, timer = null, busy = false;
async function refresh(first) {
  if (busy) return; busy = true;
  try { await pages[current].render($("#page"), first); }
  catch (e) { if (e.stale) return; if (first) $("#page").innerHTML = `<div class="card empty"><div class="big">حصلت مشكلة</div><div class="mono">${esc(e.message)}</div></div>`; else toast(e.message, true); }
  finally { busy = false; }
}
function route() {
  const name = (location.hash || "#overview").slice(1);
  current = pages[name] ? name : "overview";
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("on", a.dataset.page === current));
  $("#title").textContent = pages[current].title;
  document.title = pages[current].title + " · لوحة البوت";
  clearInterval(timer); routeGen++;
  Object.values(pages).forEach((p) => (p.wasRunning = undefined));
  $("#page").innerHTML = `<div class="empty"><span class="spin"></span></div>`;
  busy = false; refresh(true);
  if (current !== "overview" && current !== "bot") api("/api/mt5").then(setMt5Pill).catch(() => {});
  if (pages[current].every) timer = setInterval(() => !document.hidden && refresh(false), pages[current].every);
}
window.addEventListener("hashchange", route);

function tick() {
  const now = new Date(), h = now.getUTCHours();
  $("#clock").textContent = now.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }) + " · " + String(h).padStart(2, "0") + ":" + String(now.getUTCMinutes()).padStart(2, "0") + " UTC";
  const S = [["لندن", 7, 16], ["نيويورك", 13, 22], ["آسيا", 0, 9]];
  const weekend = now.getUTCDay() === 6 || (now.getUTCDay() === 0 && h < 22) || (now.getUTCDay() === 5 && h >= 22);
  $("#sessions").innerHTML = `<div class="h">السيشنات (UTC)</div>` + S.map(([n, a, b]) => { const open = !weekend && h >= a && h < b; return `<div class="sess ${open ? "open" : ""}"><span>${n}</span><b>${open ? "مفتوح" : "مقفول"}</b></div>`; }).join("") + (weekend ? `<div class="sess"><span class="amber">السوق مقفول (ويك إند)</span></div>` : "");
}
tick(); setInterval(tick, 30000);
route();
