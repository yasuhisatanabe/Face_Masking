const $ = (id) => document.getElementById(id);
const form = $("settings");
const MOSAIC_LABELS = ["", "細かい", "やや細かい", "標準", "やや粗い", "粗い"];
const BLUR_LABELS = ["", "弱い", "やや弱い", "標準", "やや強い", "強い"];
const STAGE_LABELS = {
  queued: "順番待ち",
  detect: "顔を検出中",
  verify: "誤検出を確認中",
  render: "マスクして書き出し中",
  done: "完了",
  cancelled: "中止しました",
};

let video = null;          // { id, info }
let activeJobId = null;
let hasUndownloadedResult = false;
let isScanned = false;
let excludedBySensitivity = { standard: new Set(), strict: new Set() };
let manualMasks = [];      // [{ id, start_time, end_time, cx, cy, w, h }]
let showBoxes = false;
let showOriginal = false;
let drawMode = false;
let dragStart = null;
let previewTimer = null;
let previewSeq = 0;

// --- API・表示フォーマット ---

async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let message = `サーバーエラー (${response.status})`;
    try { message = (await response.json()).detail || message; } catch { /* JSON でない応答 */ }
    throw new Error(typeof message === "string" ? message : JSON.stringify(message));
  }
  return response;
}

function formatTime(seconds, withTenths = false) {
  const safe = Math.max(0, Number(seconds) || 0);
  const mins = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  if (!withTenths) return `${mins}:${String(secs).padStart(2, "0")}`;
  const tenths = Math.floor((safe - Math.floor(safe)) * 10);
  return `${mins}:${String(secs).padStart(2, "0")}.${tenths}`;
}

function formatEta(seconds) {
  if (seconds == null || !Number.isFinite(seconds)) return "";
  if (seconds < 1) return "まもなく完了";
  if (seconds < 60) return `残り約 ${Math.ceil(seconds)} 秒`;
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  return `残り約 ${mins} 分 ${secs} 秒`;
}

// --- フォーム状態・プレビュー制御 ---

function params() {
  const data = new FormData(form);
  return {
    kind: data.get("kind"),
    strength: Number(data.get("strength")),
    scale: Number(data.get("scale")),
    character: data.get("character") || "smile",
    color: data.get("color"),
    underlay: data.get("underlay") || "mosaic",
    sensitivity: data.get("sensitivity") || "standard",
  };
}

function currentExcludedSet() {
  const sens = params().sensitivity;
  if (!excludedBySensitivity[sens]) excludedBySensitivity[sens] = new Set();
  return excludedBySensitivity[sens];
}

function syncForm() {
  const p = params();
  const isChar = p.kind === "character";
  const usesBlur = p.kind === "blur" || (isChar && p.underlay === "blur");
  $("characterField").classList.toggle("hidden", !isChar);
  $("underlayField").classList.toggle("hidden", !isChar);
  $("colorField").classList.toggle("hidden", p.kind !== "solid");
  $("strengthField").classList.toggle("hidden", p.kind === "solid" || (isChar && p.underlay === "none"));
  $("strengthLegend").textContent = usesBlur ? "ぼかしの強さ" : "モザイクの粗さ";
  $("strengthOut").textContent = (usesBlur ? BLUR_LABELS : MOSAIC_LABELS)[p.strength];
  $("scaleOut").textContent = `${p.scale.toFixed(1)} 倍`;
  $("start").textContent = isScanned ? "動画全体をマスク処理（検出キャッシュ利用）" : "動画全体をマスク処理";
}

function schedulePreview(delay = 180) {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(loadPreview, delay);
}

async function loadPreview() {
  if (!video || $("preview").classList.contains("hidden")) return;
  const seq = ++previewSeq;
  const query = new URLSearchParams({
    ...params(),
    t: $("time").value,
    show_boxes: String(showBoxes),
    show_original: String(showOriginal),
  });
  $("stage").classList.add("loading");
  $("previewError").textContent = "";
  try {
    const blob = await (await api(`/api/videos/${video.id}/preview?${query}`)).blob();
    if (seq !== previewSeq) return;
    const old = $("preview").src;
    $("preview").src = URL.createObjectURL(blob);
    if (old.startsWith("blob:")) URL.revokeObjectURL(old);
  } catch (error) {
    if (seq === previewSeq) $("previewError").textContent = error.message;
  } finally {
    if (seq === previewSeq) $("stage").classList.remove("loading");
  }
}

function setPreviewTime(seconds) {
  if (!video) return;
  const maxTime = Number($("time").max) || 0;
  const clamped = Math.min(maxTime, Math.max(0, seconds));
  $("time").value = clamped.toFixed(3);
  $("timeLabel").textContent = formatTime(clamped, true);
  schedulePreview(80);
}

function showPreviewMode() {
  $("result").pause();
  $("result").classList.add("hidden");
  $("preview").classList.remove("hidden");
  $("scrub").classList.remove("hidden");
  $("previewTools").classList.remove("hidden");
  $("stageTitle").textContent = "プレビュー";
  $("done").classList.add("hidden");
  $("running").classList.add("hidden");
  $("dirtyBanner").classList.add("hidden");
  $("start").classList.remove("hidden");
  $("start").disabled = false;
  $("scanBtn").disabled = false;
  $("jobError").textContent = "";
  syncForm();
}

function setDrawMode(enabled) {
  drawMode = enabled;
  $("toggleDraw").setAttribute("aria-pressed", String(enabled));
  $("stage").classList.toggle("draw-mode", enabled);
  $("drawOverlay").classList.toggle("hidden", !enabled);
  $("drawHint").classList.toggle("hidden", !enabled);
  $("drawRect").classList.add("hidden");
}

// --- 動画アップロード・初期化 ---

function upload(file) {
  $("uploadError").textContent = "";
  $("uploading").classList.remove("hidden");
  $("uploadName").textContent = file.name;
  const request = new XMLHttpRequest();
  request.open("POST", `/api/videos?name=${encodeURIComponent(file.name)}`);
  request.responseType = "json";
  request.upload.onprogress = (event) => {
    if (!event.lengthComputable) return;
    $("uploadBar").value = event.loaded / event.total;
    $("uploadPct").textContent = `${Math.round(event.loaded / event.total * 100)}%`;
  };
  request.onerror = () => fail("アップロードに失敗しました。サーバーが起動しているか確認してください。");
  request.onload = () => {
    if (request.status !== 200) return fail(request.response?.detail || `アップロードに失敗しました (${request.status})`);
    video = request.response;
    isScanned = false;
    hasUndownloadedResult = false;
    excludedBySensitivity = { standard: new Set(), strict: new Set() };
    manualMasks = [];
    openWorkspace();
  };
  request.send(file);

  function fail(message) {
    $("uploading").classList.add("hidden");
    $("uploadError").textContent = message;
  }
}

function openWorkspace() {
  const info = video.info;
  $("upload").classList.add("hidden");
  $("uploading").classList.add("hidden");
  $("work").classList.remove("hidden");
  const frameStep = info.fps > 0 ? (1 / info.fps) : 0.033;
  $("time").step = frameStep.toFixed(4);
  $("time").max = Math.max(0, info.duration - 0.05).toFixed(3);
  const initial = Math.min(info.duration / 2, 5);
  $("time").value = initial.toFixed(3);
  $("timeLabel").textContent = formatTime(initial, true);
  $("videoMeta").textContent = `${info.width}×${info.height}・${info.fps.toFixed(2)} fps・${formatTime(info.duration)}${info.is_hdr ? "・HDR変換" : ""}`;
  renderTrackList([]);
  renderManualList();
  $("timelineWrap").classList.add("hidden");
  showPreviewMode();
  loadPreview();
}

// --- 人物一覧・タイムライン・手動マスク同期 ---

function applyAnalysisData(data) {
  isScanned = Boolean(data.scanned);
  syncForm();
  if (!isScanned) return;
  const sens = data.sensitivity || params().sensitivity;
  excludedBySensitivity[sens] = new Set(
    data.tracks.filter((t) => t.excluded).map((t) => t.id)
  );
  renderTrackList(data.tracks);
  renderTimeline(data.timeline);
}

async function refreshAnalysis() {
  if (!video) return;
  const p = params();
  const data = await (await api(`/api/videos/${video.id}/analysis?sensitivity=${p.sensitivity}&scale=${p.scale}`)).json();
  applyAnalysisData(data);
}

async function pushSelection() {
  if (!video) return;
  const p = params();
  const data = await (await api(`/api/videos/${video.id}/selection`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      sensitivity: p.sensitivity,
      scale: p.scale,
      excluded_tracks: Array.from(currentExcludedSet()),
      manual_masks: manualMasks,
    }),
  })).json();
  applyAnalysisData(data);
  if (!$("preview").classList.contains("hidden")) {
    schedulePreview(60);
  } else {
    $("dirtyBanner").classList.remove("hidden");
  }
}

function renderTimeline(timeline) {
  const buckets = timeline?.buckets || [];
  if (!buckets.length) {
    $("timelineWrap").classList.add("hidden");
    return;
  }
  $("timelineWrap").classList.remove("hidden");
  $("timelineBar").innerHTML = buckets.map((val, idx) =>
    `<div class="timeline-cell ${val > 0 ? "masked" : ""}" data-bucket="${idx}"></div>`
  ).join("");
  const maskedCount = buckets.filter((v) => v > 0).length;
  const segments = timeline.segments || [];
  $("timelineStats").textContent = `マスク区間 ${segments.length} 箇所（全体の約 ${Math.round(maskedCount / buckets.length * 100)}%）`;
}

function renderTrackList(tracks) {
  const listEl = $("trackList");
  if (!isScanned) {
    listEl.classList.add("hidden");
    $("selectAllTracks").classList.add("hidden");
    $("deselectAllTracks").classList.add("hidden");
    $("scanBtn").classList.remove("hidden");
    $("peopleHint").textContent = "スキャン（または1回目のマスク処理）を行うと、人物ごとの除外や誤検出の解除ができます。";
    return;
  }
  $("scanBtn").classList.add("hidden");
  if (!tracks.length) {
    listEl.classList.add("hidden");
    $("selectAllTracks").classList.add("hidden");
    $("deselectAllTracks").classList.add("hidden");
    $("peopleHint").textContent = "この感度では顔が検出されませんでした。感度を「厳格」にするか、手動マスクを追加してください。";
    return;
  }
  $("selectAllTracks").classList.remove("hidden");
  $("deselectAllTracks").classList.remove("hidden");
  const activeCount = tracks.filter((t) => !t.excluded).length;
  $("peopleHint").textContent = `${tracks.length} 件の人物・候補を検出（${activeCount} 件をマスク対象に設定中）。チェックを外すと顔を残せます。`;
  listEl.classList.remove("hidden");
  listEl.innerHTML = tracks.map((t) => `
    <div class="track-card ${t.excluded ? "excluded" : ""}" data-track-id="${t.id}">
      <img src="${t.thumbnail_url}" alt="人物 #${t.id}" loading="lazy">
      <div class="track-info">
        <label class="track-title">
          <input type="checkbox" class="track-toggle" data-id="${t.id}" ${t.excluded ? "" : "checked"}>
          <span>人物 #${t.id}</span>
        </label>
        <div class="track-sub">${formatTime(t.start_time)}〜${formatTime(t.end_time)} (${t.frame_count}f)</div>
        <button type="button" class="link-btn track-jump" data-time="${(t.best_frame / video.info.fps).toFixed(3)}">この場面を表示</button>
      </div>
    </div>
  `).join("");
}

function renderManualList() {
  const listEl = $("manualList");
  $("manualCount").textContent = manualMasks.length ? `(${manualMasks.length} 件)` : "";
  $("clearManuals").classList.toggle("hidden", manualMasks.length === 0);
  if (!manualMasks.length) {
    listEl.classList.add("hidden");
    listEl.innerHTML = "";
    return;
  }
  listEl.classList.remove("hidden");
  listEl.innerHTML = manualMasks.map((m, idx) => `
    <div class="manual-item" data-idx="${idx}">
      <div>
        <strong>#${idx + 1}</strong>
        <label>開始 <input type="number" step="0.1" min="0" max="${video.info.duration.toFixed(1)}" class="m-start" value="${m.start_time.toFixed(1)}"> 秒</label>
        〜
        <label>終了 <input type="number" step="0.1" min="0" max="${video.info.duration.toFixed(1)}" class="m-end" value="${m.end_time.toFixed(1)}"> 秒</label>
      </div>
      <div class="btn-group">
        <button type="button" class="link-btn m-jump">表示</button>
        <button type="button" class="mini-btn danger-outline m-del" title="削除">×</button>
      </div>
    </div>
  `).join("");
}

// --- ジョブ実行・監視 ---

async function runScanOnly() {
  if (!video) return;
  $("scanBtn").disabled = true;
  $("start").disabled = true;
  $("jobError").textContent = "";
  try {
    const job = await (await api(`/api/videos/${video.id}/scan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sensitivity: params().sensitivity }),
    })).json();
    activeJobId = job.id;
    $("start").classList.add("hidden");
    $("running").classList.remove("hidden");
    const finished = await watchJob(job.id);
    if (finished && finished.status === "done") {
      await refreshAnalysis();
      showPreviewMode();
      loadPreview();
    }
  } catch (error) {
    showPreviewMode();
    $("jobError").textContent = error.message;
  } finally {
    activeJobId = null;
    $("scanBtn").disabled = false;
  }
}

async function startJob(event) {
  if (event) event.preventDefault();
  if (!video) return;
  setDrawMode(false);
  $("start").disabled = true;
  $("scanBtn").disabled = true;
  $("dirtyBanner").classList.add("hidden");
  $("jobError").textContent = "";
  try {
    const job = await (await api(`/api/videos/${video.id}/jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...params(),
        excluded_tracks: Array.from(currentExcludedSet()),
        manual_masks: manualMasks,
      }),
    })).json();
    activeJobId = job.id;
    $("done").classList.add("hidden");
    $("start").classList.add("hidden");
    $("running").classList.remove("hidden");
    const finished = await watchJob(job.id);
    if (finished && finished.status === "done") {
      await refreshAnalysis();
      showResult(job.id, finished.result);
    }
  } catch (error) {
    showPreviewMode();
    $("jobError").textContent = error.message;
  } finally {
    activeJobId = null;
  }
}

async function cancelActiveJob() {
  if (!activeJobId) return;
  $("cancelJobBtn").disabled = true;
  try {
    await api(`/api/jobs/${activeJobId}/cancel`, { method: "POST" });
  } catch { /* ignore */ }
}

async function watchJob(jobId) {
  $("cancelJobBtn").disabled = false;
  let transientErrors = 0;
  for (;;) {
    let job;
    try {
      job = await (await api(`/api/jobs/${jobId}`)).json();
      transientErrors = 0;
    } catch (error) {
      transientErrors += 1;
      if (transientErrors >= 5) throw error;
      await new Promise((resolve) => setTimeout(resolve, 1000));
      continue;
    }
    const baseLabel = STAGE_LABELS[job.stage] || job.stage;
    $("stageLabel").textContent = (job.cached && job.stage === "render")
      ? `${baseLabel}（検出キャッシュ利用）`
      : baseLabel;
    $("jobBar").value = job.progress;
    $("jobPct").textContent = `${Math.round(job.progress * 100)}%`;
    $("etaLabel").textContent = formatEta(job.eta_seconds);
    if (job.status === "cancelled") {
      showPreviewMode();
      $("jobError").textContent = "処理を中止しました。";
      return job;
    }
    if (job.status === "error") throw new Error(job.error || "処理に失敗しました。");
    if (job.status === "done") return job;
    await new Promise((resolve) => setTimeout(resolve, 600));
  }
}

function showResult(jobId, result) {
  hasUndownloadedResult = true;
  $("running").classList.add("hidden");
  $("done").classList.remove("hidden");
  $("dirtyBanner").classList.add("hidden");
  if (result.faces > 0 || manualMasks.length > 0) {
    const manualNote = manualMasks.length ? `（手動マスク ${manualMasks.length} 件を含む）` : "";
    $("summary").textContent = `${result.faces} 件の人物を追従し${manualNote}、${result.masked_frames} / ${result.frames} フレームをマスクしました。`;
  } else if (result.detected_faces > 0) {
    $("summary").textContent = "すべての人物のマスクが OFF になっているため、マスクなしで書き出しました。";
  } else {
    $("summary").textContent = "顔が検出されませんでした。感度を「厳格」にするか、手動スポットマスクを追加してください。";
  }
  $("download").href = `/api/jobs/${jobId}/result?download=true`;
  $("preview").classList.add("hidden");
  $("drawOverlay").classList.add("hidden");
  $("scrub").classList.add("hidden");
  $("previewTools").classList.add("hidden");
  $("stageTitle").textContent = "マスク済み動画";
  $("result").src = `/api/jobs/${jobId}/result`;
  $("result").classList.remove("hidden");
}

// --- キャラクター・リセット ---

async function loadCharacters() {
  const list = await (await api("/api/characters")).json();
  const html = list.map((c, i) => `
    <label class="choice" title="${c.label}">
      <input type="radio" name="character" value="${c.id}" ${i === 0 ? "checked" : ""}>
      <span><img src="/api/characters/${c.id}.png" alt="${c.label}"></span>
    </label>`).join("");
  $("characters").innerHTML = html + `
    <label class="choice" title="手持ちの画像を使う">
      <input type="radio" name="character" value="custom" id="customRadio">
      <span id="customSlot">画像</span>
    </label>`;
  $("customRadio").addEventListener("click", () => {
    if (!$("customRadio").dataset.ready) $("customFile").click();
  });
}

async function uploadCustomCharacter() {
  const file = $("customFile").files[0];
  if (!file || !video) return;
  $("previewError").textContent = "";
  try {
    await api(`/api/videos/${video.id}/character`, { method: "POST", body: file });
    $("customRadio").dataset.ready = "1";
    $("customRadio").checked = true;
    $("customSlot").innerHTML = `<img src="/api/videos/${video.id}/character.png?t=${Date.now()}" alt="カスタム画像">`;
    $("changeCustomBtn").classList.remove("hidden");
    if (!$("preview").classList.contains("hidden")) {
      schedulePreview(50);
    } else {
      $("dirtyBanner").classList.remove("hidden");
    }
  } catch (error) {
    if (!$("customRadio").dataset.ready) {
      form.querySelector("input[name=character]").checked = true;
    }
    $("previewError").textContent = error.message;
  } finally {
    $("customFile").value = "";
  }
}

async function resetWorkspace() {
  if (activeJobId || hasUndownloadedResult) {
    const msg = activeJobId
      ? "処理を実行中です。中止して別の動画を選びますか？"
      : "まだマスク済み動画をダウンロードしていません。破棄して別の動画を選びますか？";
    if (!confirm(msg)) return;
  }
  if (video) {
    try { await api(`/api/videos/${video.id}`, { method: "DELETE" }); } catch { /* ignore */ }
  }
  video = null;
  activeJobId = null;
  hasUndownloadedResult = false;
  isScanned = false;
  setDrawMode(false);
  $("result").pause();
  $("result").removeAttribute("src");
  $("customRadio").removeAttribute("data-ready");
  $("customSlot").textContent = "画像";
  $("changeCustomBtn").classList.add("hidden");
  $("work").classList.add("hidden");
  $("upload").classList.remove("hidden");
  $("file").value = "";
}

// --- イベント配線 ---

const drop = $("drop");
drop.addEventListener("click", () => $("file").click());
drop.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") $("file").click(); });
drop.addEventListener("dragover", (event) => { event.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  if (event.dataTransfer.files[0]) upload(event.dataTransfer.files[0]);
});
$("file").addEventListener("change", () => { if ($("file").files[0]) upload($("file").files[0]); });
$("customFile").addEventListener("change", uploadCustomCharacter);
$("changeCustomBtn").addEventListener("click", () => $("customFile").click());

$("time").addEventListener("input", () => {
  $("timeLabel").textContent = formatTime(Number($("time").value), true);
  schedulePreview();
});

$("scrub").addEventListener("click", (event) => {
  const btn = event.target.closest("button");
  if (!btn || !video) return;
  const now = Number($("time").value);
  if (btn.dataset.step) {
    setPreviewTime(now + Number(btn.dataset.step));
  } else if (btn.dataset.frame) {
    const dt = (1 / (video.info.fps || 30)) * Number(btn.dataset.frame);
    setPreviewTime(now + dt);
  }
});

$("timelineBar").addEventListener("click", (event) => {
  if (!video) return;
  const rect = $("timelineBar").getBoundingClientRect();
  if (rect.width <= 0) return;
  const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
  setPreviewTime(ratio * video.info.duration);
});

$("toggleBoxes").addEventListener("click", () => {
  showBoxes = !showBoxes;
  $("toggleBoxes").setAttribute("aria-pressed", String(showBoxes));
  schedulePreview(40);
});

$("toggleOriginal").addEventListener("click", () => {
  showOriginal = !showOriginal;
  $("toggleOriginal").setAttribute("aria-pressed", String(showOriginal));
  schedulePreview(40);
});

$("toggleDraw").addEventListener("click", () => {
  if ($("preview").classList.contains("hidden")) showPreviewMode();
  setDrawMode(!drawMode);
});

const overlay = $("drawOverlay");
overlay.addEventListener("pointerdown", (event) => {
  if (!drawMode || !video) return;
  const rect = overlay.getBoundingClientRect();
  dragStart = { x: event.clientX - rect.left, y: event.clientY - rect.top, rect };
  overlay.setPointerCapture(event.pointerId);
  const box = $("drawRect");
  box.style.left = `${dragStart.x}px`;
  box.style.top = `${dragStart.y}px`;
  box.style.width = "0px";
  box.style.height = "0px";
  box.classList.remove("hidden");
});

overlay.addEventListener("pointermove", (event) => {
  if (!dragStart) return;
  const curX = Math.min(dragStart.rect.width, Math.max(0, event.clientX - dragStart.rect.left));
  const curY = Math.min(dragStart.rect.height, Math.max(0, event.clientY - dragStart.rect.top));
  const box = $("drawRect");
  box.style.left = `${Math.min(dragStart.x, curX)}px`;
  box.style.top = `${Math.min(dragStart.y, curY)}px`;
  box.style.width = `${Math.abs(curX - dragStart.x)}px`;
  box.style.height = `${Math.abs(curY - dragStart.y)}px`;
});

overlay.addEventListener("pointerup", async (event) => {
  if (!dragStart || !video) return;
  const rect = dragStart.rect;
  const curX = Math.min(rect.width, Math.max(0, event.clientX - rect.left));
  const curY = Math.min(rect.height, Math.max(0, event.clientY - rect.top));
  const start = dragStart;
  dragStart = null;
  $("drawRect").classList.add("hidden");
  if (rect.width <= 0 || rect.height <= 0) return;

  const scaleX = video.info.width / rect.width;
  const scaleY = video.info.height / rect.height;
  let pxW = Math.abs(curX - start.x) * scaleX;
  let pxH = Math.abs(curY - start.y) * scaleY;
  const cx = ((start.x + curX) / 2) * scaleX;
  const cy = ((start.y + curY) / 2) * scaleY;
  if (pxW < 12 && pxH < 12) {
    const def = Math.max(36, Math.min(video.info.width, video.info.height) * 0.1);
    pxW = def;
    pxH = def * 1.15;
  }
  const now = Number($("time").value);
  manualMasks.push({
    id: `${Date.now().toString(36)}`,
    start_time: Math.max(0, Number((now - 0.5).toFixed(1))),
    end_time: Math.min(video.info.duration, Number((now + 1.5).toFixed(1))),
    cx: Number(cx.toFixed(1)),
    cy: Number(cy.toFixed(1)),
    w: Number(Math.max(16, pxW).toFixed(1)),
    h: Number(Math.max(16, pxH).toFixed(1)),
  });
  setDrawMode(false);
  renderManualList();
  await pushSelection();
});

$("trackList").addEventListener("change", async (event) => {
  if (!event.target.classList.contains("track-toggle")) return;
  const id = Number(event.target.dataset.id);
  const set = currentExcludedSet();
  if (event.target.checked) set.delete(id);
  else set.add(id);
  await pushSelection();
});

$("trackList").addEventListener("click", (event) => {
  const jump = event.target.closest(".track-jump");
  if (!jump) return;
  if ($("preview").classList.contains("hidden")) showPreviewMode();
  setPreviewTime(Number(jump.dataset.time));
});

$("selectAllTracks").addEventListener("click", async () => {
  currentExcludedSet().clear();
  await pushSelection();
});

$("deselectAllTracks").addEventListener("click", async () => {
  const cards = $("trackList").querySelectorAll(".track-toggle");
  const set = currentExcludedSet();
  cards.forEach((cb) => set.add(Number(cb.dataset.id)));
  await pushSelection();
});

$("manualList").addEventListener("change", async (event) => {
  const item = event.target.closest(".manual-item");
  if (!item) return;
  const mask = manualMasks[Number(item.dataset.idx)];
  if (!mask) return;
  mask.start_time = Math.max(0, Number(item.querySelector(".m-start").value) || 0);
  mask.end_time = Math.max(mask.start_time, Number(item.querySelector(".m-end").value) || mask.start_time);
  renderManualList();
  await pushSelection();
});

$("manualList").addEventListener("click", async (event) => {
  const item = event.target.closest(".manual-item");
  if (!item) return;
  const idx = Number(item.dataset.idx);
  if (event.target.closest(".m-del")) {
    manualMasks.splice(idx, 1);
    renderManualList();
    await pushSelection();
  } else if (event.target.closest(".m-jump")) {
    if ($("preview").classList.contains("hidden")) showPreviewMode();
    setPreviewTime(manualMasks[idx].start_time);
  }
});

$("clearManuals").addEventListener("click", async () => {
  manualMasks = [];
  renderManualList();
  await pushSelection();
});

$("scanBtn").addEventListener("click", runScanOnly);
$("cancelJobBtn").addEventListener("click", cancelActiveJob);
$("download").addEventListener("click", () => { hasUndownloadedResult = false; });
$("rerenderBtn").addEventListener("click", () => startJob());

form.addEventListener("input", async (event) => {
  syncForm();
  if ((event.target.name === "sensitivity" || event.target.name === "scale") && isScanned) {
    await refreshAnalysis();
  }
  if (!$("preview").classList.contains("hidden")) {
    schedulePreview();
  } else if (!$("done").classList.contains("hidden")) {
    $("dirtyBanner").classList.remove("hidden");
  }
});

form.addEventListener("submit", startJob);
$("again").addEventListener("click", () => { showPreviewMode(); loadPreview(); });
$("reset").addEventListener("click", resetWorkspace);

loadCharacters().then(syncForm).catch((error) => { $("uploadError").textContent = error.message; });
