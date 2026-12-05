// Cal Cal — food photo → calories.
// Default: on-device model (ONNX, runs in the browser, no API key).
// Optional: Claude analysis when the user has entered an Anthropic API key.

const ORT_VERSION = "1.31.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const MODEL_URL = "model/food.onnx";
const FOODS_URL = "model/foods.json";
const MODEL_CACHE = "calcal-model-v1";
const CLAUDE_MODEL = "claude-opus-5-5";

const $ = (id) => document.getElementById(id);

// ---------- Storage ----------
const store = {
  get key() { return localStorage.getItem("calcal.apiKey") || ""; },
  set key(v) { localStorage.setItem("calcal.apiKey", v); },
  get goal() { return Number(localStorage.getItem("calcal.goal")) || 2000; },
  set goal(v) { localStorage.setItem("calcal.goal", String(v)); },
  get log() {
    try { return JSON.parse(localStorage.getItem("calcal.log")) || []; } catch { return []; }
  },
  set log(v) { localStorage.setItem("calcal.log", JSON.stringify(v)); },
};
const todayStr = () => new Date().toLocaleDateString("sv-SE"); // YYYY-MM-DD local

// ---------- On-device model ----------
let foodsMeta = null; // {input_size, resize, classes:[...]}
let session = null;
let ort = null;
let modelReady = null; // promise

function setStatus(text) { $("modelStatus").textContent = text; }

async function fetchWithCache(url, onProgress) {
  let cache = null;
  try { cache = await caches.open(MODEL_CACHE); } catch { /* no Cache API (e.g. http) */ }
  const hit = cache && (await cache.match(url));
  if (hit) return hit.arrayBuffer();

  const res = await fetch(url);
  if (!res.ok) throw new Error(`โหลดโมเดลไม่สำเร็จ (${res.status})`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress?.(got, total);
  }
  const buf = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  if (cache) await cache.put(url, new Response(buf, { headers: { "content-type": "application/octet-stream" } }));
  return buf.buffer;
}

function loadModel() {
  if (modelReady) return modelReady;
  modelReady = (async () => {
    setStatus("กำลังโหลดโมเดล...");
    const [ortMod, meta] = await Promise.all([
      import(`${ORT_BASE}ort.wasm.min.mjs`),
      fetch(FOODS_URL).then((r) => r.json()),
    ]);
    ort = ortMod;
    ort.env.wasm.wasmPaths = ORT_BASE;
    if (!self.crossOriginIsolated) ort.env.wasm.numThreads = 1; // threads need COOP/COEP (not on GitHub Pages)
    foodsMeta = meta;
    fillFoodList();
    const buf = await fetchWithCache(MODEL_URL, (got, total) => {
      setStatus(total ? `กำลังโหลดโมเดล ${Math.round((got / total) * 100)}% (ครั้งแรกครั้งเดียว)` : `กำลังโหลดโมเดล ${(got / 1e6).toFixed(1)} MB`);
    });
    setStatus("กำลังเตรียมโมเดล...");
    session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    setStatus(`✅ โมเดลพร้อมใช้งานแบบออฟไลน์ — รู้จักอาหาร ${foodsMeta.classes.length} เมนู`);
  })().catch((err) => {
    modelReady = null;
    setStatus("❌ " + (err.message || err));
    throw err;
  });
  return modelReady;
}

function preprocess(img) {
  // Same as training: resize shorter side to `resize`, center-crop `input_size`, RGB in [0,1], NCHW.
  const S = foodsMeta.input_size;
  const w = img.naturalWidth, h = img.naturalHeight;
  const side = Math.min(w, h) * (S / foodsMeta.resize);
  const c = document.createElement("canvas");
  c.width = c.height = S;
  const ctx = c.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, (w - side) / 2, (h - side) / 2, side, side, 0, 0, S, S);
  const px = ctx.getImageData(0, 0, S, S).data;
  const out = new Float32Array(3 * S * S);
  for (let i = 0, n = S * S; i < n; i++) {
    out[i] = px[i * 4] / 255;
    out[n + i] = px[i * 4 + 1] / 255;
    out[2 * n + i] = px[i * 4 + 2] / 255;
  }
  return new ort.Tensor("float32", out, [1, 3, S, S]);
}

async function classify(img) {
  await loadModel();
  const t0 = performance.now();
  const { probs } = await session.run({ image: preprocess(img) });
  const p = probs.data;
  const top = [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, 5);
  return { top: top.map((i) => ({ food: foodsMeta.classes[i], p: p[i] })), ms: performance.now() - t0 };
}

const foodToItem = (f) => ({
  id: f.id, name: f.th, portion: f.serving, grams: f.grams, calories: f.kcal,
  protein_g: f.protein, carbs_g: f.carbs, fat_g: f.fat, qty: 1,
});

// ---------- Camera ----------
let stream = null;
let imageDataUrl = null;
let currentResult = null;

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1440 } },
      audio: false,
    });
    const video = $("video");
    video.srcObject = stream;
    video.hidden = false;
    $("preview").hidden = true;
    $("placeholder").hidden = true;
    $("startCamBtn").hidden = true;
    $("snapBtn").hidden = false;
  } catch (err) {
    alert("เปิดกล้องไม่ได้: " + err.message + "\nลองใช้ปุ่ม 'เลือกรูป' แทน");
  }
}

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  $("video").hidden = true;
  $("snapBtn").hidden = true;
  $("startCamBtn").hidden = false;
  $("startCamBtn").textContent = "📷 ถ่ายใหม่";
}

function drawResized(source, w, h) {
  const MAX = 1280;
  const scale = Math.min(1, MAX / Math.max(w, h));
  const canvas = $("canvas");
  canvas.width = Math.round(w * scale);
  canvas.height = Math.round(h * scale);
  canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.9);
}

function setImage(dataUrl) {
  imageDataUrl = dataUrl;
  const img = $("preview");
  img.src = dataUrl;
  img.hidden = false;
  $("placeholder").hidden = true;
  $("analyzeBtn").disabled = false;
  $("claudeBtn").disabled = false;
  $("resultCard").hidden = true;
  img.decode().then(analyzeLocal); // analyse straight away
}

function snap() {
  const video = $("video");
  const url = drawResized(video, video.videoWidth, video.videoHeight);
  stopCamera();
  setImage(url);
}

function loadFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const img = new Image();
    img.onload = () => {
      stopCamera();
      setImage(drawResized(img, img.naturalWidth, img.naturalHeight));
    };
    img.src = reader.result;
  };
  reader.readAsDataURL(file);
}

// ---------- Analysis: on-device ----------
function showLoading(text) {
  const card = $("resultCard");
  card.hidden = false;
  $("resultBody").innerHTML = `<div class="spinner"></div><p class="muted center">${text}</p>`;
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function analyzeLocal() {
  if (!imageDataUrl) return;
  showLoading("กำลังวิเคราะห์ในเครื่อง...");
  $("analyzeBtn").disabled = true;
  try {
    const { top, ms } = await classify($("preview"));
    const best = top[0];
    currentResult = {
      source: "local",
      items: [foodToItem(best.food)],
      candidates: top,
      activeId: best.food.id,
      confidence: best.p,
      ms,
    };
    renderResult();
  } catch (err) {
    $("resultBody").innerHTML = `<p class="error">❌ ${escapeHtml(err.message || err)}</p>`;
  } finally {
    $("analyzeBtn").disabled = false;
  }
}

// ---------- Analysis: Claude (optional) ----------
const SCHEMA = {
  type: "object",
  additionalProperties: false,
  required: ["is_food", "items", "total_calories", "confidence", "notes"],
  properties: {
    is_food: { type: "boolean" },
    items: {
      type: "array",
      items: {
        type: "object",
        additionalProperties: false,
        required: ["name", "portion", "grams", "calories", "protein_g", "carbs_g", "fat_g"],
        properties: {
          name: { type: "string", description: "ชื่ออาหารภาษาไทย" },
          portion: { type: "string", description: "ขนาดที่เห็นในรูป เช่น 1 จาน, 2 ชิ้น" },
          grams: { type: "number" },
          calories: { type: "number" },
          protein_g: { type: "number" },
          carbs_g: { type: "number" },
          fat_g: { type: "number" },
        },
      },
    },
    total_calories: { type: "number" },
    confidence: { type: "string", enum: ["low", "medium", "high"] },
    notes: { type: "string", description: "ข้อสังเกตหรือคำแนะนำสั้นๆ ภาษาไทย" },
  },
};

const SYSTEM = `คุณเป็นนักโภชนาการที่เชี่ยวชาญอาหารไทยและอาหารสากล
ดูรูปอาหารแล้วแยกแต่ละรายการที่เห็น ประมาณปริมาณ (กรัม) จากขนาดภาชนะและสิ่งอ้างอิงในรูป
แล้วประมาณพลังงาน (kcal) และสารอาหารหลักของแต่ละรายการ รวมน้ำมัน น้ำตาล ซอส ที่น่าจะใช้ในการปรุงด้วย
ถ้าผู้ใช้ให้รายละเอียดเพิ่มเติม ให้ใช้ข้อมูลนั้นเป็นหลัก
ถ้ารูปไม่มีอาหาร ให้ is_food=false และ items เป็นอาร์เรย์ว่าง
ตอบเป็นภาษาไทย`;

async function analyzeClaude() {
  if (!store.key || !imageDataUrl) return;
  showLoading("Claude กำลังวิเคราะห์...");
  $("claudeBtn").disabled = true;
  const hint = $("hint").value.trim();
  let Anthropic = null;
  try {
    ({ default: Anthropic } = await import("https://esm.sh/@anthropic-ai/sdk"));
    const client = new Anthropic({ apiKey: store.key, dangerouslyAllowBrowser: true });
    const response = await client.beta.messages.create({
      model: CLAUDE_MODEL,
      max_tokens: 16000,
      betas: ["server-side-fallback-2026-07-01"],
      fallbacks: "default",
      output_config: { effort: "medium", format: { type: "json_schema", schema: SCHEMA } },
      system: SYSTEM,
      messages: [{
        role: "user",
        content: [
          { type: "image", source: { type: "base64", media_type: "image/jpeg", data: imageDataUrl.split(",")[1] } },
          { type: "text", text: hint ? `รายละเอียดเพิ่มเติมจากผู้ใช้: ${hint}` : "วิเคราะห์แคลอรี่ของอาหารในรูปนี้" },
        ],
      }],
    });
    if (response.stop_reason === "refusal") throw new Error("AI ปฏิเสธการวิเคราะห์รูปนี้ ลองใช้รูปอื่น");
    if (response.stop_reason === "max_tokens") throw new Error("คำตอบยาวเกินไป ลองใหม่อีกครั้ง");
    const textBlock = response.content.find((b) => b.type === "text");
    if (!textBlock) throw new Error("ไม่ได้รับผลลัพธ์จาก AI");
    const d = JSON.parse(textBlock.text);
    d.items.forEach((it) => (it.qty = 1));
    currentResult = {
      source: "claude",
      items: d.is_food ? d.items : [],
      confidenceText: { low: "ต่ำ", medium: "ปานกลาง", high: "สูง" }[d.confidence] || d.confidence,
      notes: d.notes,
    };
    renderResult();
  } catch (err) {
    let msg = err.message || String(err);
    if (!Anthropic) msg = "โหลด Claude SDK ไม่ได้ ตรวจสอบอินเทอร์เน็ต";
    else if (err instanceof Anthropic.AuthenticationError) msg = "API Key ไม่ถูกต้อง กรุณาตรวจสอบในหน้าตั้งค่า";
    else if (err instanceof Anthropic.RateLimitError) msg = "เรียกใช้บ่อยเกินไป กรุณารอสักครู่แล้วลองใหม่";
    else if (err instanceof Anthropic.APIConnectionError) msg = "เชื่อมต่อไม่ได้ ตรวจสอบอินเทอร์เน็ต";
    $("resultBody").innerHTML = `<p class="error">❌ ${escapeHtml(msg)}</p>`;
  } finally {
    $("claudeBtn").disabled = false;
  }
}

// ---------- Rendering ----------
const r0 = (n) => Math.round(n);
const escapeHtml = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function totals(items) {
  return items.reduce(
    (t, it) => ({
      kcal: t.kcal + it.calories * it.qty,
      p: t.p + it.protein_g * it.qty,
      c: t.c + it.carbs_g * it.qty,
      f: t.f + it.fat_g * it.qty,
    }),
    { kcal: 0, p: 0, c: 0, f: 0 }
  );
}

function fillFoodList() {
  $("foodList").innerHTML = foodsMeta.classes
    .map((f) => `<option value="${escapeHtml(f.th)}">${escapeHtml(f.en)} · ${f.kcal} kcal</option>`)
    .join("");
}

function findFood(text) {
  const q = text.trim().toLowerCase();
  if (!q || !foodsMeta) return null;
  return foodsMeta.classes.find((f) => f.th.toLowerCase() === q || f.en.toLowerCase() === q)
    || foodsMeta.classes.find((f) => f.th.toLowerCase().includes(q) || f.en.toLowerCase().includes(q));
}

function renderResult() {
  const d = currentResult;
  const body = $("resultBody");
  let html = "";

  if (d.source === "local") {
    const pct = Math.round(d.confidence * 100);
    if (d.confidence < 0.35) {
      html += `<div class="warn">🤔 ไม่ค่อยแน่ใจ (${pct}%) — เลือกเมนูที่ถูกต้องด้านล่าง หรือค้นหาเพิ่ม</div>`;
    }
    html += `<div class="label">ใช่เมนูไหน?</div><div class="chips">${d.candidates
      .map((c) => `<button class="chip ${c.food.id === d.activeId ? "active" : ""}" data-id="${c.food.id}">
        ${escapeHtml(c.food.th)} <small>${Math.round(c.p * 100)}%</small></button>`)
      .join("")}</div>`;
  }

  if (!d.items.length) {
    html += `<p>🤔 ไม่พบอาหารในรายการ</p>`;
  }
  html += d.items
    .map((it, i) => `
      <div class="item">
        <div class="item-name">${escapeHtml(it.name)}</div>
        <div class="item-kcal">${r0(it.calories * it.qty)} kcal</div>
        <div class="item-meta">${escapeHtml(it.portion)} · ~${r0(it.grams * it.qty)} g · P ${r0(it.protein_g * it.qty)} / C ${r0(it.carbs_g * it.qty)} / F ${r0(it.fat_g * it.qty)} g</div>
        <div class="qty">จำนวน
          <button data-i="${i}" data-d="-0.5">−</button>
          <span>${it.qty}×</span>
          <button data-i="${i}" data-d="0.5">+</button>
          <button class="rm" data-rm="${i}" aria-label="ลบรายการ">🗑️</button>
        </div>
      </div>`)
    .join("");

  if (d.items.length) {
    const t = totals(d.items);
    html += `
      <div class="total-row"><span>รวม</span><span>${r0(t.kcal)} kcal</span></div>
      <div class="macros">
        <div><b>${r0(t.p)} g</b>โปรตีน</div>
        <div><b>${r0(t.c)} g</b>คาร์บ</div>
        <div><b>${r0(t.f)} g</b>ไขมัน</div>
      </div>`;
  }

  html += `<div class="add-food">
      <input id="addFoodInput" type="text" list="foodList" placeholder="➕ เพิ่มอาหารอื่นในจาน เช่น ไข่ดาว, ข้าว..." />
      <button id="addFoodBtn" class="btn secondary">เพิ่ม</button>
    </div>`;

  if (d.source === "local") html += `<div class="label" style="margin-top:8px">วิเคราะห์ในเครื่อง ${r0(d.ms)} ms · ค่าแคลอรี่ต่อ 1 ที่ทั่วไป ปรับจำนวนได้</div>`;
  if (d.source === "claude") html += `<div class="label" style="margin-top:8px">วิเคราะห์โดย Claude · ความมั่นใจ: ${escapeHtml(d.confidenceText)}</div>`;
  if (d.notes) html += `<div class="note">💡 ${escapeHtml(d.notes)}</div>`;
  if (d.items.length) html += `<button id="addLogBtn" class="btn primary wide" style="margin-top:12px">➕ เพิ่มลงบันทึกวันนี้</button>`;
  body.innerHTML = html;

  body.querySelectorAll(".chip").forEach((b) =>
    b.addEventListener("click", () => {
      const f = foodsMeta.classes.find((x) => x.id === b.dataset.id);
      const i = d.items.findIndex((it) => it.id === d.activeId);
      const item = foodToItem(f);
      if (i >= 0) { item.qty = d.items[i].qty; d.items[i] = item; } else d.items.unshift(item);
      d.activeId = f.id;
      renderResult();
    })
  );
  body.querySelectorAll(".qty button[data-d]").forEach((b) =>
    b.addEventListener("click", () => {
      const it = d.items[Number(b.dataset.i)];
      it.qty = Math.max(0.5, it.qty + Number(b.dataset.d));
      renderResult();
    })
  );
  body.querySelectorAll("[data-rm]").forEach((b) =>
    b.addEventListener("click", () => {
      d.items.splice(Number(b.dataset.rm), 1);
      renderResult();
    })
  );
  const addFood = () => {
    const f = findFood($("addFoodInput").value);
    if (!f) { $("addFoodInput").value = ""; $("addFoodInput").placeholder = "ไม่พบเมนูนี้ ลองพิมพ์ใหม่"; return; }
    d.items.push(foodToItem(f));
    renderResult();
  };
  $("addFoodBtn").addEventListener("click", addFood);
  $("addFoodInput").addEventListener("keydown", (e) => e.key === "Enter" && addFood());
  $("addLogBtn")?.addEventListener("click", addToLog);
}

function makeThumb() {
  const img = $("preview");
  const c = document.createElement("canvas");
  c.width = c.height = 96;
  const s = Math.min(img.naturalWidth, img.naturalHeight);
  c.getContext("2d").drawImage(img, (img.naturalWidth - s) / 2, (img.naturalHeight - s) / 2, s, s, 0, 0, 96, 96);
  return c.toDataURL("image/jpeg", 0.7);
}

function addToLog() {
  const items = currentResult.items.filter((it) => it.qty > 0);
  if (!items.length) return;
  const t = totals(items);
  const log = store.log;
  log.push({
    id: Date.now(),
    date: todayStr(),
    time: new Date().toLocaleTimeString("th-TH", { hour: "2-digit", minute: "2-digit" }),
    name: items.map((it) => it.name).join(", "),
    kcal: r0(t.kcal),
    thumb: makeThumb(),
  });
  store.log = log;
  $("addLogBtn").textContent = "✅ เพิ่มแล้ว";
  $("addLogBtn").disabled = true;
  renderLog();
}

function renderLog() {
  const cutoff = new Date(Date.now() - 14 * 86400000).toLocaleDateString("sv-SE");
  const log = store.log.filter((e) => e.date >= cutoff); // keep 14 days
  store.log = log;

  const today = log.filter((e) => e.date === todayStr());
  const sum = today.reduce((s, e) => s + e.kcal, 0);
  const goal = store.goal;
  $("todayKcal").textContent = sum.toLocaleString();
  $("goalKcal").textContent = goal.toLocaleString();
  $("progressBar").style.width = Math.min(100, (sum / goal) * 100) + "%";
  $("progressBar").classList.toggle("over", sum > goal);
  $("remainText").textContent =
    sum <= goal ? `เหลืออีก ${(goal - sum).toLocaleString()} kcal` : `เกินเป้า ${(sum - goal).toLocaleString()} kcal`;

  $("logEmpty").hidden = today.length > 0;
  $("logList").innerHTML = today
    .slice()
    .reverse()
    .map((e) => `
    <li>
      <img src="${e.thumb}" alt="" />
      <div class="info"><div class="name">${escapeHtml(e.name)}</div><div class="time">${e.time}</div></div>
      <div class="kcal">${e.kcal}</div>
      <button class="del" data-id="${e.id}" aria-label="ลบ">✕</button>
    </li>`)
    .join("");
  $("logList").querySelectorAll(".del").forEach((b) =>
    b.addEventListener("click", () => {
      store.log = store.log.filter((e) => e.id !== Number(b.dataset.id));
      renderLog();
    })
  );
}

// ---------- Settings ----------
function openSettings() {
  $("apiKeyInput").value = store.key;
  $("goalInput").value = store.goal;
  $("settingsDlg").showModal();
}

function syncClaudeBox() { $("claudeBox").hidden = !store.key; }

$("settingsDlg").addEventListener("close", () => {
  if ($("settingsDlg").returnValue !== "save") return;
  store.key = $("apiKeyInput").value.trim();
  const g = Number($("goalInput").value);
  if (g >= 500) store.goal = g;
  syncClaudeBox();
  renderLog();
});

// ---------- Wire up ----------
$("settingsBtn").addEventListener("click", openSettings);
$("startCamBtn").addEventListener("click", startCamera);
$("snapBtn").addEventListener("click", snap);
$("fileInput").addEventListener("change", (e) => loadFile(e.target.files[0]));
$("analyzeBtn").addEventListener("click", analyzeLocal);
$("claudeBtn").addEventListener("click", analyzeClaude);
$("clearLogBtn").addEventListener("click", () => {
  if (!confirm("ล้างบันทึกของวันนี้ทั้งหมด?")) return;
  store.log = store.log.filter((e) => e.date !== todayStr());
  renderLog();
});

syncClaudeBox();
renderLog();
loadModel().catch(() => {}); // start downloading the model right away
