import Anthropic from "https://esm.sh/@anthropic-ai/sdk";

const MODEL = "claude-opus-5-5";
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

// ---------- Camera ----------
let stream = null;
let imageDataUrl = null; // resized JPEG data URL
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
  return canvas.toDataURL("image/jpeg", 0.85);
}

function setImage(dataUrl) {
  imageDataUrl = dataUrl;
  const img = $("preview");
  img.src = dataUrl;
  img.hidden = false;
  $("placeholder").hidden = true;
  $("analyzeBtn").disabled = false;
  $("resultCard").hidden = true;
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

// ---------- Claude analysis ----------
const SCHEMA = {
  type: "object",
  additionalProperties: false,
  required: ["is_food", "items", "total_calories", "confidence", "notes"],
  properties: {
    is_food: { type: "boolean", description: "รูปนี้มีอาหารหรือเครื่องดื่มหรือไม่" },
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

async function analyze() {
  if (!store.key) {
    alert("กรุณาใส่ Anthropic API Key ในหน้าตั้งค่าก่อน");
    openSettings();
    return;
  }
  if (!imageDataUrl) return;

  const card = $("resultCard");
  const body = $("resultBody");
  card.hidden = false;
  body.innerHTML = `<div class="spinner"></div><p class="muted" style="text-align:center">กำลังวิเคราะห์อาหาร...</p>`;
  $("analyzeBtn").disabled = true;
  card.scrollIntoView({ behavior: "smooth" });

  const client = new Anthropic({ apiKey: store.key, dangerouslyAllowBrowser: true });
  const base64 = imageDataUrl.split(",")[1];
  const hint = $("hint").value.trim();

  try {
    const response = await client.beta.messages.create({
      model: MODEL,
      max_tokens: 16000,
      betas: ["server-side-fallback-2026-07-01"],
      fallbacks: "default",
      output_config: { effort: "medium", format: { type: "json_schema", schema: SCHEMA } },
      system: SYSTEM,
      messages: [
        {
          role: "user",
          content: [
            { type: "image", source: { type: "base64", media_type: "image/jpeg", data: base64 } },
            { type: "text", text: hint ? `รายละเอียดเพิ่มเติมจากผู้ใช้: ${hint}` : "วิเคราะห์แคลอรี่ของอาหารในรูปนี้" },
          ],
        },
      ],
    });

    if (response.stop_reason === "refusal") {
      throw new Error("AI ปฏิเสธการวิเคราะห์รูปนี้ ลองใช้รูปอื่น");
    }
    if (response.stop_reason === "max_tokens") {
      throw new Error("คำตอบยาวเกินไป ลองใหม่อีกครั้ง");
    }
    const textBlock = response.content.find((b) => b.type === "text");
    if (!textBlock) throw new Error("ไม่ได้รับผลลัพธ์จาก AI");
    const data = JSON.parse(textBlock.text);
    data.items.forEach((it) => (it.qty = 1));
    currentResult = data;
    renderResult();
  } catch (err) {
    let msg = err.message || String(err);
    if (err instanceof Anthropic.AuthenticationError) msg = "API Key ไม่ถูกต้อง กรุณาตรวจสอบในหน้าตั้งค่า";
    else if (err instanceof Anthropic.RateLimitError) msg = "เรียกใช้บ่อยเกินไป กรุณารอสักครู่แล้วลองใหม่";
    else if (err instanceof Anthropic.APIConnectionError) msg = "เชื่อมต่อไม่ได้ ตรวจสอบอินเทอร์เน็ต";
    body.innerHTML = `<p class="error">❌ ${escapeHtml(msg)}</p>`;
  } finally {
    $("analyzeBtn").disabled = false;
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

function renderResult() {
  const d = currentResult;
  const body = $("resultBody");
  if (!d.is_food || d.items.length === 0) {
    body.innerHTML = `<p>🤔 ไม่พบอาหารในรูปนี้</p>${d.notes ? `<div class="note">${escapeHtml(d.notes)}</div>` : ""}`;
    return;
  }
  const t = totals(d.items);
  const conf = { low: "ต่ำ", medium: "ปานกลาง", high: "สูง" }[d.confidence] || d.confidence;
  body.innerHTML = `
    ${d.items
      .map(
        (it, i) => `
      <div class="item">
        <div class="item-name">${escapeHtml(it.name)}</div>
        <div class="item-kcal">${r0(it.calories * it.qty)} kcal</div>
        <div class="item-meta">${escapeHtml(it.portion)} · ~${r0(it.grams * it.qty)} g · P ${r0(it.protein_g * it.qty)} / C ${r0(it.carbs_g * it.qty)} / F ${r0(it.fat_g * it.qty)} g</div>
        <div class="qty">จำนวน
          <button data-i="${i}" data-d="-0.5">−</button>
          <span>${it.qty}×</span>
          <button data-i="${i}" data-d="0.5">+</button>
        </div>
      </div>`
      )
      .join("")}
    <div class="total-row"><span>รวม</span><span>${r0(t.kcal)} kcal</span></div>
    <div class="macros">
      <div><b>${r0(t.p)} g</b>โปรตีน</div>
      <div><b>${r0(t.c)} g</b>คาร์บ</div>
      <div><b>${r0(t.f)} g</b>ไขมัน</div>
    </div>
    <div class="label">ความมั่นใจ: ${conf}</div>
    ${d.notes ? `<div class="note">💡 ${escapeHtml(d.notes)}</div>` : ""}
    <button id="addLogBtn" class="btn primary wide" style="margin-top:12px">➕ เพิ่มลงบันทึกวันนี้</button>
  `;
  body.querySelectorAll(".qty button").forEach((b) =>
    b.addEventListener("click", () => {
      const it = d.items[Number(b.dataset.i)];
      it.qty = Math.max(0, it.qty + Number(b.dataset.d));
      renderResult();
    })
  );
  $("addLogBtn").addEventListener("click", addToLog);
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
  // keep last 14 days only
  const cutoff = new Date(Date.now() - 14 * 86400000).toLocaleDateString("sv-SE");
  let log = store.log.filter((e) => e.date >= cutoff);
  store.log = log;

  const today = log.filter((e) => e.date === todayStr());
  const sum = today.reduce((s, e) => s + e.kcal, 0);
  const goal = store.goal;
  $("todayKcal").textContent = sum.toLocaleString();
  $("goalKcal").textContent = goal.toLocaleString();
  const pct = Math.min(100, (sum / goal) * 100);
  $("progressBar").style.width = pct + "%";
  $("progressBar").classList.toggle("over", sum > goal);
  $("remainText").textContent =
    sum <= goal ? `เหลืออีก ${(goal - sum).toLocaleString()} kcal` : `เกินเป้า ${(sum - goal).toLocaleString()} kcal`;

  $("logEmpty").hidden = today.length > 0;
  $("logList").innerHTML = today
    .slice()
    .reverse()
    .map(
      (e) => `
    <li>
      <img src="${e.thumb}" alt="" />
      <div class="info"><div class="name">${escapeHtml(e.name)}</div><div class="time">${e.time}</div></div>
      <div class="kcal">${e.kcal}</div>
      <button class="del" data-id="${e.id}" aria-label="ลบ">✕</button>
    </li>`
    )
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

$("settingsDlg").addEventListener("close", () => {
  if ($("settingsDlg").returnValue !== "save") return;
  store.key = $("apiKeyInput").value.trim();
  const g = Number($("goalInput").value);
  if (g >= 500) store.goal = g;
  renderLog();
});

// ---------- Wire up ----------
$("settingsBtn").addEventListener("click", openSettings);
$("startCamBtn").addEventListener("click", startCamera);
$("snapBtn").addEventListener("click", snap);
$("fileInput").addEventListener("change", (e) => loadFile(e.target.files[0]));
$("analyzeBtn").addEventListener("click", analyze);
$("clearLogBtn").addEventListener("click", () => {
  if (!confirm("ล้างบันทึกของวันนี้ทั้งหมด?")) return;
  store.log = store.log.filter((e) => e.date !== todayStr());
  renderLog();
});

renderLog();
if (!store.key) setTimeout(openSettings, 300);
