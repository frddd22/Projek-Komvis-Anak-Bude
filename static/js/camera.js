/* Fruit Freshness Detection AI - kamera, unggah/batch, bounding box 3-tingkat, analitik DB & modal evaluasi */
(function () {
  "use strict";

  const FRAME_WIDTH = 640;
  const JPEG_QUALITY = 0.78;
  const INTERVAL_MS = 320;
  const PREDICT_TIMEOUT_MS = 15000;

  const COLORS = {
    Fresh: { stroke: "#47d172", fill: "rgba(71, 209, 114, 0.12)", text: "#05210e" },
    Warning: { stroke: "#f5b942", fill: "rgba(245, 185, 66, 0.14)", text: "#231702" },
    Rotten: { stroke: "#f26d4b", fill: "rgba(242, 109, 75, 0.14)", text: "#1e0703" },
    Unknown: { stroke: "#93b8a3", fill: "rgba(147, 184, 163, 0.10)", text: "#061811" },
  };

  const FRUIT_ID = {
    apple: "Apel",
    avocado: "Alpukat",
    banana: "Pisang",
    beetroot: "Bit",
    bitter_gourd: "Pare",
    bottle_gourd: "Labu Air",
    cabbage: "Kubis",
    capsicum: "Paprika",
    carrot: "Wortel",
    cauliflower: "Kembang Kol",
    cherry: "Ceri",
    chilli: "Cabai",
    coconut: "Kelapa",
    cucumber: "Timun",
    eggplant: "Terong",
    ginger: "Jahe",
    grape: "Anggur",
    grapes: "Anggur",
    green_orange: "Jeruk Hijau",
    guava: "Jambu",
    jujube: "Bidara",
    kiwi: "Kiwi",
    lemon: "Lemon",
    maize: "Jagung",
    mango: "Mangga",
    melon: "Melon",
    okra: "Okra",
    onion: "Bawang Merah",
    orange: "Jeruk",
    papaya: "Pepaya",
    peach: "Persik",
    pear: "Pir",
    peas: "Kacang Polong",
    pineapple: "Nanas",
    pomegranate: "Delima",
    potato: "Kentang",
    radish: "Lobak",
    strawberry: "Stroberi",
    tomato: "Tomat",
    turnip: "Lobak Putih",
    watermelon: "Semangka",
    buah: "Buah",
  };

  // DOM Elements
  const btnMetrics = document.getElementById("btnMetrics");
  const metricsModal = document.getElementById("metricsModal");
  const btnCloseMetrics = document.getElementById("btnCloseMetrics");
  const metricsBody = document.getElementById("metricsBody");

  const confirmModal = document.getElementById("confirmModal");
  const confirmTitle = document.getElementById("confirmTitle");
  const confirmMessage = document.getElementById("confirmMessage");
  const btnConfirmCancel = document.getElementById("btnConfirmCancel");
  const btnConfirmCancelX = document.getElementById("btnConfirmCancelX");
  const btnConfirmOk = document.getElementById("btnConfirmOk");

  const modelStatusChip = document.getElementById("modelStatusChip");
  const modelStatusText = document.getElementById("modelStatusText");
  const camStatus = document.getElementById("camStatus");
  const camStatusText = document.getElementById("camStatusText");

  const tabCamera = document.getElementById("tabCamera");
  const tabUpload = document.getElementById("tabUpload");

  const stage = document.getElementById("stage");
  const video = document.getElementById("video");
  const previewImage = document.getElementById("previewImage");
  const overlay = document.getElementById("overlay");
  const viewfinder = document.getElementById("viewfinder");
  const stageHud = document.getElementById("stageHud");
  const hudPrimary = document.getElementById("hudPrimary");
  const hudLatency = document.getElementById("hudLatency");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const btnChooseFile = document.getElementById("btnChooseFile");

  const batchStrip = document.getElementById("batchStrip");
  const batchStripSummary = document.getElementById("batchStripSummary");
  const batchThumbs = document.getElementById("batchThumbs");

  const cameraControls = document.getElementById("cameraControls");
  const btnStart = document.getElementById("btnStart");
  const btnPause = document.getElementById("btnPause");
  const btnStop = document.getElementById("btnStop");
  const btnSnapshotCam = document.getElementById("btnSnapshotCam");
  const cameraSelect = document.getElementById("cameraSelect");

  const uploadControls = document.getElementById("uploadControls");
  const btnUploadNew = document.getElementById("btnUploadNew");
  const btnReanalyze = document.getElementById("btnReanalyze");
  const btnSnapshotUpload = document.getElementById("btnSnapshotUpload");
  const btnClearUpload = document.getElementById("btnClearUpload");
  const samplesBar = document.getElementById("samplesBar");
  const samplesList = document.getElementById("samplesList");

  const confSlider = document.getElementById("confSlider");
  const confValue = document.getElementById("confValue");
  const fruitOnlyToggle = document.getElementById("fruitOnlyToggle");
  const mirrorWrap = document.getElementById("mirrorWrap");
  const mirrorToggle = document.getElementById("mirrorToggle");
  const voiceToggle = document.getElementById("voiceToggle");
  const modeLabel = document.getElementById("modeLabel");

  const alertBox = document.getElementById("alertBox");
  const alertText = document.getElementById("alertText");
  const alertClose = document.getElementById("alertClose");

  const statsScopeLabel = document.getElementById("statsScopeLabel");
  const freshScoreBadge = document.getElementById("freshScoreBadge");
  const statTotal = document.getElementById("statTotal");
  const statFresh = document.getElementById("statFresh");
  const statWarning = document.getElementById("statWarning");
  const statRotten = document.getElementById("statRotten");
  const ratioFresh = document.getElementById("ratioFresh");
  const ratioWarning = document.getElementById("ratioWarning");
  const ratioRotten = document.getElementById("ratioRotten");
  const ratioFreshText = document.getElementById("ratioFreshText");
  const ratioWarningText = document.getElementById("ratioWarningText");
  const ratioRottenText = document.getElementById("ratioRottenText");

  const panelTabCurrent = document.getElementById("panelTabCurrent");
  const panelTabHistory = document.getElementById("panelTabHistory");
  const historyCount = document.getElementById("historyCount");
  const currentPane = document.getElementById("currentPane");
  const historyPane = document.getElementById("historyPane");
  const activeItemCaption = document.getElementById("activeItemCaption");
  const dbSummary = document.getElementById("dbSummary");
  const dbBarFresh = document.getElementById("dbBarFresh");
  const dbBarWarning = document.getElementById("dbBarWarning");
  const dbBarRotten = document.getElementById("dbBarRotten");
  const dbBarLegend = document.getElementById("dbBarLegend");
  const resultsEl = document.getElementById("results");
  const btnExportCsv = document.getElementById("btnExportCsv");
  const btnExportHistory = document.getElementById("btnExportHistory");
  const btnClearHistory = document.getElementById("btnClearHistory");
  const historyList = document.getElementById("historyList");

  // State
  const grab = document.createElement("canvas");
  let activeMode = "camera"; // "camera" | "upload"
  let stream = null;
  let running = false;
  let paused = false;
  let timer = null;
  let activeController = null;
  let consecutiveErrors = 0;
  let currentUploadFiles = [];
  let batchItems = [];
  let lastRenderData = null;
  let confirmResolver = null;

  function translateFruit(name) {
    if (!name) return "Buah";
    const key = name.toLowerCase().trim().replace(/[\s-]+/g, "_");
    return FRUIT_ID[key] || name;
  }

  function getConfThreshold() {
    return Number(confSlider.value) / 100;
  }

  /* ---------- Confirm Modal ---------- */
  function askConfirm(title, message, okLabel) {
    return new Promise(function (resolve) {
      confirmResolver = resolve;
      confirmTitle.textContent = title || "Konfirmasi Tindakan";
      confirmMessage.textContent = message || "Apakah Anda yakin?";
      btnConfirmOk.textContent = okLabel || "Ya, Hapus";
      confirmModal.hidden = false;
      btnConfirmCancel.focus();
    });
  }

  function closeConfirm(accepted) {
    confirmModal.hidden = true;
    if (confirmResolver) {
      const done = confirmResolver;
      confirmResolver = null;
      done(accepted);
    }
  }

  btnConfirmCancel.addEventListener("click", function () { closeConfirm(false); });
  btnConfirmCancelX.addEventListener("click", function () { closeConfirm(false); });
  btnConfirmOk.addEventListener("click", function () { closeConfirm(true); });
  confirmModal.addEventListener("click", function (e) {
    if (e.target === confirmModal) closeConfirm(false);
  });

  document.addEventListener("keydown", function (e) {
    if (e.key !== "Escape") return;
    if (!confirmModal.hidden) closeConfirm(false);
    else if (!metricsModal.hidden) metricsModal.hidden = true;
  });

  /* ---------- Web Speech API ---------- */
  const SPEAK_COOLDOWN_MS = 2600;
  const STABLE_FRAMES = 2;
  let lastSpoken = "";
  let candidate = "";
  let candidateCount = 0;
  let lastSpeakTime = 0;
  let idVoice = null;

  function pickVoice() {
    if (!("speechSynthesis" in window)) return;
    const voices = window.speechSynthesis.getVoices();
    idVoice =
      voices.find(function (v) {
        return v.lang && v.lang.toLowerCase().startsWith("id");
      }) || null;
  }
  if ("speechSynthesis" in window) {
    pickVoice();
    window.speechSynthesis.onvoiceschanged = pickVoice;
  }

  function speak(text) {
    if (!("speechSynthesis" in window) || !voiceToggle.checked || !text) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "id-ID";
    if (idVoice) u.voice = idVoice;
    u.rate = 1;
    window.speechSynthesis.speak(u);
  }

  function describeDetection(d) {
    const fruitId = translateFruit(d.fruit);
    const state =
      d.condition ||
      (d.status === "Fresh" ? "segar" : d.status === "Warning" ? "kurang segar" : d.status === "Rotten" ? "busuk" : "");
    return state ? fruitId + " " + state.toLowerCase() : "";
  }

  function announce(detections, immediate) {
    const parts = (detections || []).slice(0, 3).map(describeDetection).filter(Boolean);
    const signature = parts.slice().sort().join(", ");

    if (immediate) {
      if (signature) speak(parts.join(", "));
      return;
    }

    if (signature === candidate) {
      candidateCount += 1;
    } else {
      candidate = signature;
      candidateCount = 1;
    }
    if (candidateCount < STABLE_FRAMES) return;
    if (!signature) {
      lastSpoken = "";
      return;
    }
    if (signature === lastSpoken) return;
    if (Date.now() - lastSpeakTime < SPEAK_COOLDOWN_MS) return;

    lastSpoken = signature;
    lastSpeakTime = Date.now();
    speak(parts.join(", "));
  }

  function resetVoice() {
    lastSpoken = "";
    candidate = "";
    candidateCount = 0;
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  }

  voiceToggle.addEventListener("change", function () {
    if (!voiceToggle.checked && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  });

  /* ---------- UI Helpers ---------- */
  function setCamStatus(state, text) {
    camStatus.dataset.state = state;
    camStatusText.textContent = text;
  }

  function showError(message) {
    alertText.textContent = message;
    alertBox.hidden = false;
  }

  function clearError() {
    alertBox.hidden = true;
    alertText.textContent = "";
  }
  alertClose.addEventListener("click", clearError);

  function clearOverlay() {
    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  function updateSummaryStats(stats, scopeText) {
    const total = stats.total || 0;
    const fresh = stats.fresh || 0;
    const warning = stats.warning || 0;
    const rotten = stats.rotten || 0;

    statsScopeLabel.textContent = scopeText || "Frame aktif";
    statTotal.textContent = String(total);
    statFresh.textContent = String(fresh);
    statWarning.textContent = String(warning);
    statRotten.textContent = String(rotten);

    const freshPct = total > 0 ? Math.round((fresh / total) * 100) : 0;
    const warnPct = total > 0 ? Math.round((warning / total) * 100) : 0;
    const rottenPct = total > 0 ? Math.max(0, 100 - freshPct - warnPct) : 0;

    ratioFresh.style.width = freshPct + "%";
    ratioWarning.style.width = warnPct + "%";
    ratioRotten.style.width = rottenPct + "%";
    ratioFreshText.textContent = freshPct + "% Segar";
    ratioWarningText.textContent = warnPct + "% Kurang";
    ratioRottenText.textContent = rottenPct + "% Busuk";

    if (total === 0) {
      freshScoreBadge.textContent = "--";
      freshScoreBadge.className = "fresh-score";
    } else if (freshPct >= 65) {
      freshScoreBadge.textContent = freshPct + "% Segar";
      freshScoreBadge.className = "fresh-score good";
    } else if (rottenPct < 50) {
      freshScoreBadge.textContent = freshPct + "% Segar";
      freshScoreBadge.className = "fresh-score warn";
    } else {
      freshScoreBadge.textContent = freshPct + "% Segar";
      freshScoreBadge.className = "fresh-score bad";
    }
  }

  function setEmptyMessage(listEl, text) {
    listEl.innerHTML = "";
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = text;
    listEl.appendChild(li);
  }

  function resetResults(emptyMessage) {
    lastRenderData = null;
    activeItemCaption.hidden = true;
    activeItemCaption.textContent = "";
    updateSummaryStats({ total: 0, fresh: 0, warning: 0, rotten: 0 }, "Frame aktif");
    hudLatency.textContent = "-- ms";
    setEmptyMessage(
      resultsEl,
      emptyMessage || "Belum ada buah yang terdeteksi. Mulai kamera atau unggah foto buah."
    );
    clearOverlay();
  }

  /* ---------- Persistent SQLite History ---------- */
  async function loadHistoryFromServer() {
    try {
      const res = await fetch("/api/history?limit=40");
      if (!res.ok) return;
      const payload = await res.json();
      const items = payload.items || [];
      const totals = payload.totals || {
        total_inspections: 0,
        total_fruits: 0,
        total_fresh: 0,
        total_warning: 0,
        total_rotten: 0,
      };

      const tf = totals.total_fruits || 0;
      const tA = totals.total_fresh || 0;
      const tB = totals.total_warning || 0;
      const tC = totals.total_rotten || 0;

      historyCount.textContent = String(totals.total_inspections);
      dbSummary.textContent =
        totals.total_inspections + " inspeksi tersimpan \u2022 " + tf + " buah dianalisis";

      const pA = tf > 0 ? Math.round((tA / tf) * 100) : 0;
      const pB = tf > 0 ? Math.round((tB / tf) * 100) : 0;
      const pC = tf > 0 ? Math.max(0, 100 - pA - pB) : 0;
      dbBarFresh.style.width = pA + "%";
      dbBarWarning.style.width = pB + "%";
      dbBarRotten.style.width = pC + "%";
      dbBarLegend.textContent =
        "Grade A: " + tA + " (" + pA + "%) \u2022 Grade B: " + tB + " (" + pB + "%) \u2022 Grade C: " + tC + " (" + pC + "%)";

      const hasItems = items.length > 0;
      btnExportCsv.disabled = !hasItems;
      btnExportHistory.disabled = !hasItems;
      btnClearHistory.disabled = !hasItems;

      if (!hasItems) {
        setEmptyMessage(historyList, "Riwayat deteksi di database masih kosong.");
        return;
      }

      historyList.innerHTML = "";
      items.forEach(function (item) {
        const li = document.createElement("li");
        li.className = "history-item";

        if (item.thumbnail_url) {
          const thumb = document.createElement("img");
          thumb.className = "history-thumb";
          thumb.src = item.thumbnail_url;
          thumb.alt = "Snapshot";
          li.appendChild(thumb);
        } else {
          const ph = document.createElement("div");
          ph.className = "history-thumb-placeholder";
          ph.textContent = "NO IMG";
          li.appendChild(ph);
        }

        const content = document.createElement("div");
        content.className = "history-content";

        const top = document.createElement("div");
        top.className = "history-top";
        const srcSpan = document.createElement("span");
        srcSpan.textContent = item.source;
        const dtSpan = document.createElement("span");
        dtSpan.textContent = item.created_at ? item.created_at.replace("T", " ").slice(0, 19) : "";
        top.append(srcSpan, dtSpan);

        const sum = document.createElement("div");
        sum.className = "history-summary";
        sum.textContent = item.summary;
        sum.title = item.summary;

        const badges = document.createElement("div");
        badges.className = "history-badges";
        const bA = document.createElement("span");
        bA.className = "hb a";
        bA.textContent = "A: " + (item.fresh || 0);
        const bB = document.createElement("span");
        bB.className = "hb b";
        bB.textContent = "B: " + (item.warning || 0);
        const bC = document.createElement("span");
        bC.className = "hb c";
        bC.textContent = "C: " + (item.rotten || 0);
        badges.append(bA, bB, bC);

        content.append(top, sum, badges);

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "history-del-btn";
        delBtn.title = "Hapus riwayat ini";
        delBtn.setAttribute("aria-label", "Hapus riwayat");
        delBtn.textContent = "\u00d7";
        delBtn.addEventListener("click", async function () {
          const ok = await askConfirm(
            "Hapus Riwayat",
            "Hapus catatan inspeksi #" + item.id + " (" + item.source + ") dari database?",
            "Hapus"
          );
          if (!ok) return;
          const resp = await fetch("/api/history/" + item.id, { method: "DELETE" });
          if (resp.ok) loadHistoryFromServer();
        });

        li.append(content, delBtn);
        historyList.appendChild(li);
      });
    } catch (_) {
      // Abaikan jika server sedang offline
    }
  }

  function renderResults(data, overrideStats, scopeText, captionText) {
    lastRenderData = data;
    updateSummaryStats(overrideStats || data.stats, scopeText || "Frame aktif");

    if (captionText) {
      activeItemCaption.textContent = captionText;
      activeItemCaption.hidden = false;
    } else {
      activeItemCaption.hidden = true;
      activeItemCaption.textContent = "";
    }

    hudLatency.textContent = data.inference_ms != null ? data.inference_ms + " ms" : "-- ms";
    if (data.mode === "yolo+mobilenet") {
      modeLabel.textContent = "YOLOv8 + MobileNetV2";
    } else if (data.mode === "full-frame-fallback") {
      modeLabel.textContent = "Analisis Frame Penuh";
    } else {
      modeLabel.textContent = "Mode Cadangan";
    }

    resultsEl.innerHTML = "";
    if (!data.detections || data.detections.length === 0) {
      let emptyMsg =
        "Tidak ada dari 5 buah target (Pisang, Mangga, Apel, Alpukat, Pepaya) yang terdeteksi. Coba dekatkan buah atau turunkan Ambang Deteksi.";
      if (data.filtered_out && data.filtered_out.length > 0) {
        const names = data.filtered_out.map(translateFruit).join(", ");
        emptyMsg =
          "Objek terdeteksi di luar 5 buah target dan disaring: " +
          names +
          ". Hanya Pisang, Mangga, Apel, Alpukat, dan Pepaya yang ditampilkan.";
      }
      setEmptyMessage(resultsEl, emptyMsg);
      return;
    }

    data.detections.forEach(function (d, index) {
      const li = document.createElement("li");
      li.className = (d.status || "unknown").toLowerCase();
      const freshPct = ((d.fresh_prob != null ? d.fresh_prob : d.confidence) * 100).toFixed(1);
      const conditionLabel =
        d.condition ||
        (d.status === "Fresh" ? "Segar" : d.status === "Warning" ? "Kurang Segar" : d.status === "Rotten" ? "Busuk" : "Tidak diketahui");
      const fruitId = translateFruit(d.fruit);

      const row = document.createElement("div");
      row.className = "row";

      const nameWrap = document.createElement("div");
      nameWrap.className = "name-wrap";
      const idxTag = document.createElement("span");
      idxTag.className = "idx-tag";
      idxTag.textContent = "#" + (index + 1);
      const name = document.createElement("span");
      name.className = "name";
      name.textContent = fruitId;
      nameWrap.append(idxTag, name);

      if (d.grade) {
        const gradePill = document.createElement("span");
        gradePill.className = "grade-pill";
        gradePill.textContent = "Grade " + d.grade;
        nameWrap.appendChild(gradePill);
      }

      const badge = document.createElement("span");
      badge.className = "badge";
      badge.textContent = conditionLabel;
      row.append(nameWrap, badge);

      const bar = document.createElement("div");
      bar.className = "bar";
      const fill = document.createElement("span");
      fill.style.width = Math.max(0, Math.min(100, Number(freshPct))) + "%";
      bar.appendChild(fill);

      const confRow = document.createElement("div");
      confRow.className = "conf-row";
      const leftConf = document.createElement("span");
      leftConf.textContent = "Skor segar: " + freshPct + "%";
      const rightConf = document.createElement("span");
      rightConf.textContent =
        d.detection_confidence != null
          ? "YOLO: " + (d.detection_confidence * 100).toFixed(0) + "%"
          : "Frame penuh";
      confRow.append(leftConf, rightConf);

      li.append(row, bar, confRow);

      if (d.recommendation) {
        const adv = document.createElement("div");
        adv.className = "det-advice";
        adv.textContent = "Saran: " + d.recommendation;
        li.appendChild(adv);
      }

      if (d.supported_by_classifier === false && d.note) {
        const warnNote = document.createElement("div");
        warnNote.className = "det-warn-note";
        warnNote.textContent = d.note;
        li.appendChild(warnNote);
      }

      resultsEl.appendChild(li);
    });
  }

  /* ---------- Bounding Box ---------- */
  function drawRoundedRect(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(x, y, w, h, radius);
    } else {
      ctx.moveTo(x + radius, y);
      ctx.lineTo(x + w - radius, y);
      ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
      ctx.lineTo(x + w, y + h - radius);
      ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
      ctx.lineTo(x + radius, y + h);
      ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
      ctx.lineTo(x, y + radius);
      ctx.quadraticCurveTo(x, y, x + radius, y);
    }
    ctx.closePath();
  }

  function drawBoxes(data) {
    if (!data) return;
    const dpr = window.devicePixelRatio || 1;
    const cw = stage.clientWidth;
    const ch = stage.clientHeight;
    if (cw === 0 || ch === 0) return;

    overlay.width = cw * dpr;
    overlay.height = ch * dpr;
    const ctx = overlay.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const scale = Math.min(cw / data.width, ch / data.height);
    const offX = (cw - data.width * scale) / 2;
    const offY = (ch - data.height * scale) / 2;

    ctx.lineWidth = 2.5;
    ctx.font = "600 13px 'Segoe UI', system-ui, sans-serif";
    ctx.textBaseline = "middle";

    (data.detections || []).forEach(function (d, index) {
      const palette = COLORS[d.status] || COLORS.Unknown;
      const x = offX + d.box[0] * scale;
      const y = offY + d.box[1] * scale;
      const w = (d.box[2] - d.box[0]) * scale;
      const h = (d.box[3] - d.box[1]) * scale;

      drawRoundedRect(ctx, x, y, w, h, 8);
      ctx.fillStyle = palette.fill;
      ctx.fill();
      ctx.strokeStyle = palette.stroke;
      ctx.stroke();

      const fruitId = translateFruit(d.fruit);
      const statusId = d.condition || (d.status === "Fresh" ? "Segar" : d.status === "Warning" ? "Kurang" : "Busuk");
      const score = ((d.fresh_prob != null ? d.fresh_prob : d.confidence) * 100).toFixed(0);
      const text = "#" + (index + 1) + " " + fruitId + " \u2022 " + statusId + " (" + score + "%)";
      const padX = 9;
      const pillH = 24;
      const tw = ctx.measureText(text).width + padX * 2;
      const tx = Math.max(4, Math.min(x, cw - tw - 4));
      const ty = y - pillH - 4 >= 4 ? y - pillH - 4 : Math.min(y + 4, ch - pillH - 4);

      drawRoundedRect(ctx, tx, ty, tw, pillH, 6);
      ctx.fillStyle = palette.stroke;
      ctx.fill();

      ctx.fillStyle = palette.text;
      ctx.fillText(text, tx + padX, ty + pillH / 2 + 0.5);
    });
  }

  window.addEventListener("resize", function () {
    if (lastRenderData) drawBoxes(lastRenderData);
  });

  /* ---------- Mode Switching ---------- */
  function switchTab(mode) {
    if (mode === activeMode) return;
    activeMode = mode;
    clearError();

    if (mode === "camera") {
      tabCamera.classList.add("active");
      tabCamera.setAttribute("aria-selected", "true");
      tabUpload.classList.remove("active");
      tabUpload.setAttribute("aria-selected", "false");

      stage.dataset.input = "camera";
      video.hidden = false;
      previewImage.hidden = true;
      dropzone.hidden = true;
      batchStrip.hidden = true;
      cameraControls.hidden = false;
      uploadControls.hidden = true;
      mirrorWrap.hidden = false;

      if (!running) {
        stageHud.hidden = true;
        viewfinder.hidden = true;
        resetResults("Belum ada buah yang terdeteksi. Tekan Mulai Kamera.");
      }
    } else {
      if (running) stopCamera();
      tabUpload.classList.add("active");
      tabUpload.setAttribute("aria-selected", "true");
      tabCamera.classList.remove("active");
      tabCamera.setAttribute("aria-selected", "false");

      stage.dataset.input = "upload";
      video.hidden = true;
      viewfinder.hidden = true;
      cameraControls.hidden = true;
      uploadControls.hidden = false;
      mirrorWrap.hidden = true;

      if (currentUploadFiles.length > 0) {
        previewImage.hidden = false;
        dropzone.hidden = true;
        stage.classList.add("has-image");
        stageHud.hidden = false;
        batchStrip.hidden = batchItems.length <= 1;
      } else {
        previewImage.hidden = true;
        dropzone.hidden = false;
        batchStrip.hidden = true;
        stage.classList.remove("has-image");
        stageHud.hidden = true;
        resetResults("Unggah satu atau banyak foto buah, atau pilih contoh di bawah.");
      }
    }
  }

  tabCamera.addEventListener("click", function () { switchTab("camera"); });
  tabUpload.addEventListener("click", function () { switchTab("upload"); });

  /* ---------- Panel Sub-Tabs (Hasil / Riwayat DB) ---------- */
  panelTabCurrent.addEventListener("click", function () {
    panelTabCurrent.classList.add("active");
    panelTabCurrent.setAttribute("aria-selected", "true");
    panelTabHistory.classList.remove("active");
    panelTabHistory.setAttribute("aria-selected", "false");
    currentPane.hidden = false;
    historyPane.hidden = true;
  });

  panelTabHistory.addEventListener("click", function () {
    panelTabHistory.classList.add("active");
    panelTabHistory.setAttribute("aria-selected", "true");
    panelTabCurrent.classList.remove("active");
    panelTabCurrent.setAttribute("aria-selected", "false");
    historyPane.hidden = false;
    currentPane.hidden = true;
    loadHistoryFromServer();
  });

  btnClearHistory.addEventListener("click", async function () {
    const ok = await askConfirm(
      "Hapus Semua Riwayat",
      "Seluruh catatan inspeksi dan thumbnail snapshot di database akan dihapus permanen. Lanjutkan?",
      "Ya, Hapus Semua"
    );
    if (!ok) return;
    await fetch("/api/history", { method: "DELETE" });
    loadHistoryFromServer();
  });

  btnExportHistory.addEventListener("click", function () {
    window.location.href = "/api/history/export?format=json";
  });

  btnExportCsv.addEventListener("click", function () {
    window.location.href = "/api/history/export?format=csv";
  });

  /* ---------- Simpan Snapshot PNG ---------- */
  function downloadAnnotatedCanvas(sourceEl, renderData, isMirrored) {
    const sw = sourceEl.videoWidth || sourceEl.naturalWidth || sourceEl.width;
    const sh = sourceEl.videoHeight || sourceEl.naturalHeight || sourceEl.height;
    if (!sw || !sh) return;

    const snap = document.createElement("canvas");
    snap.width = sw;
    snap.height = sh;
    const ctx = snap.getContext("2d");

    if (isMirrored) {
      ctx.save();
      ctx.translate(sw, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(sourceEl, 0, 0, sw, sh);
      ctx.restore();
    } else {
      ctx.drawImage(sourceEl, 0, 0, sw, sh);
    }

    if (renderData && renderData.detections) {
      const scaleX = sw / renderData.width;
      const scaleY = sh / renderData.height;
      ctx.lineWidth = Math.max(2, sw * 0.004);
      const fontSize = Math.max(14, Math.round(sw * 0.022));
      ctx.font = "600 " + fontSize + "px 'Segoe UI', system-ui, sans-serif";
      ctx.textBaseline = "middle";

      renderData.detections.forEach(function (d, idx) {
        const palette = COLORS[d.status] || COLORS.Unknown;
        const x = d.box[0] * scaleX;
        const y = d.box[1] * scaleY;
        const w = (d.box[2] - d.box[0]) * scaleX;
        const h = (d.box[3] - d.box[1]) * scaleY;

        ctx.strokeStyle = palette.stroke;
        ctx.strokeRect(x, y, w, h);

        const fruitId = translateFruit(d.fruit);
        const statusId = d.condition || (d.status === "Fresh" ? "Segar" : d.status === "Warning" ? "Kurang" : "Busuk");
        const score = ((d.fresh_prob != null ? d.fresh_prob : d.confidence) * 100).toFixed(0);
        const label = "#" + (idx + 1) + " " + fruitId + " - " + statusId + " (" + score + "%)";
        const tw = ctx.measureText(label).width + 16;
        const th = fontSize + 12;
        const ty = y - th >= 0 ? y - th : y;
        ctx.fillStyle = palette.stroke;
        ctx.fillRect(x, ty, tw, th);
        ctx.fillStyle = palette.text;
        ctx.fillText(label, x + 8, ty + th / 2);
      });
    }

    const a = document.createElement("a");
    a.href = snap.toDataURL("image/png");
    a.download = "fruit-freshness-" + Date.now() + ".png";
    a.click();
  }

  function captureVideoFrame(widthLimit) {
    const ratio = video.videoHeight / video.videoWidth;
    const snap = document.createElement("canvas");
    snap.width = widthLimit ? Math.min(widthLimit, video.videoWidth) : video.videoWidth;
    snap.height = Math.round(snap.width * ratio);
    const gctx = snap.getContext("2d");
    if (mirrorToggle.checked) {
      gctx.save();
      gctx.translate(snap.width, 0);
      gctx.scale(-1, 1);
      gctx.drawImage(video, 0, 0, snap.width, snap.height);
      gctx.restore();
    } else {
      gctx.drawImage(video, 0, 0, snap.width, snap.height);
    }
    return snap;
  }

  // Capture SATU frame, kirim ke backend untuk deteksi + simpan DB, lalu unduh frame yang sama persis
  btnSnapshotCam.addEventListener("click", async function () {
    if (video.videoWidth === 0) return;
    btnSnapshotCam.disabled = true;
    try {
      const capturedCanvas = captureVideoFrame(FRAME_WIDTH);
      const image = capturedCanvas.toDataURL("image/jpeg", JPEG_QUALITY);
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image: image,
          conf: getConfThreshold(),
          fruit_only: fruitOnlyToggle.checked,
          fallback_full_frame: false,
          save_history: true,
          save_snapshot: true,
          source: "Snapshot Kamera",
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Gagal menyimpan snapshot.");

      downloadAnnotatedCanvas(capturedCanvas, data, false);
      renderResults(data);
      drawBoxes(data);
      loadHistoryFromServer();
    } catch (err) {
      showError("Gagal menyimpan snapshot: " + err.message);
    } finally {
      btnSnapshotCam.disabled = !running;
    }
  });

  btnSnapshotUpload.addEventListener("click", function () {
    downloadAnnotatedCanvas(previewImage, lastRenderData, false);
  });

  /* ---------- Kamera Real-Time ---------- */
  function applyMirror() {
    video.classList.toggle("mirrored", mirrorToggle.checked);
  }
  mirrorToggle.addEventListener("change", applyMirror);
  applyMirror();

  async function populateCameras() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter(function (d) { return d.kind === "videoinput"; });
      if (cams.length <= 1) {
        cameraSelect.hidden = true;
        return;
      }
      const prev = cameraSelect.value;
      cameraSelect.innerHTML = "";
      cams.forEach(function (cam, idx) {
        const opt = document.createElement("option");
        opt.value = cam.deviceId;
        opt.textContent = cam.label || ("Kamera " + (idx + 1));
        cameraSelect.appendChild(opt);
      });
      if (prev) cameraSelect.value = prev;
      cameraSelect.hidden = false;
    } catch (_) {
      cameraSelect.hidden = true;
    }
  }

  async function detectOnce() {
    if (!running || paused || video.videoWidth === 0 || activeMode !== "camera") return;

    const ratio = video.videoHeight / video.videoWidth;
    grab.width = FRAME_WIDTH;
    grab.height = Math.round(FRAME_WIDTH * ratio);
    const gctx = grab.getContext("2d");

    if (mirrorToggle.checked) {
      gctx.save();
      gctx.translate(grab.width, 0);
      gctx.scale(-1, 1);
      gctx.drawImage(video, 0, 0, grab.width, grab.height);
      gctx.restore();
    } else {
      gctx.drawImage(video, 0, 0, grab.width, grab.height);
    }

    const image = grab.toDataURL("image/jpeg", JPEG_QUALITY);
    activeController = new AbortController();
    const timeoutId = setTimeout(function () {
      if (activeController) activeController.abort();
    }, PREDICT_TIMEOUT_MS);

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: activeController.signal,
        body: JSON.stringify({
          image: image,
          conf: getConfThreshold(),
          fruit_only: fruitOnlyToggle.checked,
          fallback_full_frame: false,
          save_history: false,
        }),
      });
      const data = await res.json();
      if (!running || paused || activeMode !== "camera") return;
      if (!res.ok) throw new Error(data.error || "Server mengembalikan kesalahan.");

      consecutiveErrors = 0;
      clearError();
      renderResults(data);
      drawBoxes(data);
      announce(data.detections, false);
    } catch (err) {
      if (!running || err.name === "AbortError") return;
      consecutiveErrors += 1;
      if (consecutiveErrors === 1 || consecutiveErrors % 5 === 0) {
        showError("Prediksi gagal: " + err.message);
      }
    } finally {
      clearTimeout(timeoutId);
      activeController = null;
    }
  }

  async function loop() {
    if (!running || paused) return;
    await detectOnce();
    const backoff = consecutiveErrors > 0 ? Math.min(2500, INTERVAL_MS * (1 + consecutiveErrors)) : INTERVAL_MS;
    if (running && !paused) timer = setTimeout(loop, backoff);
  }

  async function startCamera(deviceId) {
    clearError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Browser ini tidak mendukung akses kamera. Gunakan Google Chrome dan buka lewat http://127.0.0.1:5000.");
      setCamStatus("error", "Kamera tidak tersedia");
      return;
    }

    btnStart.disabled = true;
    const videoConstraints = deviceId
      ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
      : { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" };

    try {
      if (stream) {
        stream.getTracks().forEach(function (t) { t.stop(); });
      }
      stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
      video.srcObject = stream;
      await video.play();

      stage.classList.add("live");
      viewfinder.hidden = false;
      stageHud.hidden = false;
      hudPrimary.textContent = "LIVE";
      hudPrimary.className = "hud-pill live";

      running = true;
      paused = false;
      consecutiveErrors = 0;
      btnPause.disabled = false;
      btnPause.textContent = "Jeda";
      btnStop.disabled = false;
      btnSnapshotCam.disabled = false;
      setCamStatus("on", "Kamera aktif");

      await populateCameras();
      loop();
    } catch (err) {
      btnStart.disabled = false;
      setCamStatus("error", "Kamera gagal");
      if (err.name === "NotAllowedError") {
        showError("Izin kamera ditolak. Klik ikon kamera di address bar browser, izinkan akses, lalu coba lagi.");
      } else if (err.name === "NotFoundError") {
        showError("Webcam tidak ditemukan. Pastikan kamera terpasang atau gunakan tab Unggah & Batch.");
      } else {
        showError("Kamera tidak dapat dibuka: " + err.message);
      }
    }
  }

  function togglePause() {
    if (!running) return;
    paused = !paused;
    if (paused) {
      clearTimeout(timer);
      if (activeController) activeController.abort();
      btnPause.textContent = "Lanjutkan";
      setCamStatus("paused", "Dijeda");
      hudPrimary.textContent = "JEDA";
      hudPrimary.className = "hud-pill paused";
    } else {
      btnPause.textContent = "Jeda";
      setCamStatus("on", "Kamera aktif");
      hudPrimary.textContent = "LIVE";
      hudPrimary.className = "hud-pill live";
      loop();
    }
  }

  function stopCamera() {
    running = false;
    paused = false;
    clearTimeout(timer);
    if (activeController) activeController.abort();
    if (stream) {
      stream.getTracks().forEach(function (t) { t.stop(); });
      stream = null;
    }
    video.srcObject = null;
    stage.classList.remove("live");
    viewfinder.hidden = true;
    if (activeMode === "camera") stageHud.hidden = true;
    btnStart.disabled = false;
    btnPause.disabled = true;
    btnPause.textContent = "Jeda";
    btnStop.disabled = true;
    btnSnapshotCam.disabled = true;
    setCamStatus("off", "Kamera mati");
    if (activeMode === "camera") resetResults();
    resetVoice();
  }

  btnStart.addEventListener("click", function () { startCamera(cameraSelect.value || undefined); });
  btnPause.addEventListener("click", togglePause);
  btnStop.addEventListener("click", stopCamera);
  cameraSelect.addEventListener("change", function () {
    if (running) startCamera(cameraSelect.value);
  });
  window.addEventListener("beforeunload", stopCamera);

  /* ---------- Mode Unggah Satuan & Batch ---------- */
  function selectBatchItem(index, batchStats) {
    const item = batchItems[index];
    if (!item) return;

    Array.from(batchThumbs.children).forEach(function (el, idx) {
      el.classList.toggle("active", idx === index);
    });

    previewImage.onload = function () {
      if (item.result && item.result.ok !== false) {
        drawBoxes(item.result);
      } else {
        clearOverlay();
      }
    };
    previewImage.src = item.objectUrl;
    hudPrimary.textContent = "BATCH " + (index + 1) + "/" + batchItems.length;

    const scopeText = "Total batch (" + batchStats.total_images + " foto)";
    const caption = "Detail foto #" + (index + 1) + ": " + item.file.name;

    if (item.result && item.result.ok !== false) {
      clearError();
      renderResults(item.result, batchStats, scopeText, caption);
      if (previewImage.complete) drawBoxes(item.result);
    } else {
      const errMsg = (item.result && item.result.error) || "Gagal membaca file gambar.";
      lastRenderData = null;
      clearOverlay();
      updateSummaryStats(batchStats, scopeText);
      activeItemCaption.textContent = caption;
      activeItemCaption.hidden = false;
      hudLatency.textContent = "Gagal";
      resultsEl.innerHTML = "";
      const li = document.createElement("li");
      li.className = "error-item";
      li.textContent = "Foto ini gagal diproses: " + errMsg;
      resultsEl.appendChild(li);
      showError("Foto '" + item.file.name + "' gagal diproses: " + errMsg);
    }
  }

  async function analyzeFiles(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (files.length === 0) return;

    clearError();
    batchItems.forEach(function (it) { URL.revokeObjectURL(it.objectUrl); });
    batchItems = [];
    currentUploadFiles = files;

    btnReanalyze.disabled = false;
    btnSnapshotUpload.disabled = false;
    btnClearUpload.disabled = false;

    if (files.length === 1) {
      batchStrip.hidden = true;
      const file = files[0];
      const objectUrl = URL.createObjectURL(file);
      previewImage.onload = function () {
        if (lastRenderData) drawBoxes(lastRenderData);
      };
      previewImage.src = objectUrl;
      previewImage.hidden = false;
      dropzone.hidden = true;
      stage.classList.add("has-image");
      stageHud.hidden = false;
      hudPrimary.textContent = "GAMBAR";
      hudPrimary.className = "hud-pill";
      hudLatency.textContent = "Menganalisis...";

      const formData = new FormData();
      formData.append("file", file);
      formData.append("conf", String(getConfThreshold()));
      formData.append("fruit_only", String(fruitOnlyToggle.checked));
      formData.append("fallback_full_frame", "true");
      formData.append("save_history", "true");
      formData.append("save_snapshot", "true");

      try {
        const res = await fetch("/api/predict", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Analisis gambar gagal.");

        renderResults(data, null, "Gambar aktif", "File: " + file.name);
        drawBoxes(data);
        announce(data.detections, true);
        loadHistoryFromServer();
      } catch (err) {
        hudLatency.textContent = "Gagal";
        showError("Analisis gambar gagal: " + err.message);
      }
      return;
    }

    // Batch upload (> 1 file)
    const firstUrl = URL.createObjectURL(files[0]);
    previewImage.src = firstUrl;
    previewImage.hidden = false;
    dropzone.hidden = true;
    stage.classList.add("has-image");
    stageHud.hidden = false;
    hudPrimary.textContent = "BATCH (" + files.length + " FOTO)";
    hudPrimary.className = "hud-pill";
    hudLatency.textContent = "Memproses batch...";
    clearOverlay();

    const formData = new FormData();
    files.forEach(function (f) { formData.append("files", f); });
    formData.append("conf", String(getConfThreshold()));
    formData.append("fruit_only", String(fruitOnlyToggle.checked));
    formData.append("fallback_full_frame", "true");

    try {
      const res = await fetch("/api/predict/batch", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Analisis batch gagal.");

      const bStats = data.batch_stats;
      const summaryParts = [
        bStats.fresh + "A",
        bStats.warning + "B",
        bStats.rotten + "C",
      ];
      if (bStats.failed_images > 0) summaryParts.push(bStats.failed_images + " gagal");

      batchStripSummary.textContent =
        "Batch " + bStats.total_images + " foto \u2022 " + bStats.total + " buah (" + summaryParts.join(" / ") + ")";
      batchStrip.hidden = false;
      batchThumbs.innerHTML = "";

      files.forEach(function (f, idx) {
        const objUrl = idx === 0 ? firstUrl : URL.createObjectURL(f);
        const itemResult = data.items[idx] || { ok: false, error: "Tidak ada respons server." };
        batchItems.push({ file: f, objectUrl: objUrl, result: itemResult });

        const card = document.createElement("button");
        card.type = "button";
        card.className = "batch-thumb-card" + (idx === 0 ? " active" : "") + (itemResult.ok ? "" : " failed");
        card.title = f.name;

        const img = document.createElement("img");
        img.src = objUrl;
        img.alt = f.name;

        const meta = document.createElement("div");
        meta.className = "batch-thumb-meta";
        if (itemResult.ok) {
          const st = itemResult.stats;
          meta.textContent = st.fresh + "A / " + (st.warning || 0) + "B / " + st.rotten + "C";
        } else {
          meta.textContent = "Gagal";
        }

        card.append(img, meta);
        card.addEventListener("click", function () { selectBatchItem(idx, bStats); });
        batchThumbs.appendChild(card);
      });

      selectBatchItem(0, bStats);
      loadHistoryFromServer();
    } catch (err) {
      hudLatency.textContent = "Gagal";
      showError("Analisis batch gagal: " + err.message);
    }
  }

  function clearUploadedImage() {
    batchItems.forEach(function (it) { URL.revokeObjectURL(it.objectUrl); });
    batchItems = [];
    currentUploadFiles = [];
    batchStrip.hidden = true;
    batchThumbs.innerHTML = "";
    previewImage.src = "";
    previewImage.hidden = true;
    dropzone.hidden = false;
    stage.classList.remove("has-image");
    stageHud.hidden = true;
    btnReanalyze.disabled = true;
    btnSnapshotUpload.disabled = true;
    btnClearUpload.disabled = true;
    fileInput.value = "";
    resetResults("Unggah satu atau banyak foto buah, atau pilih contoh di bawah.");
    resetVoice();
  }

  dropzone.addEventListener("click", function (e) {
    if (e.target !== btnChooseFile) fileInput.click();
  });
  btnChooseFile.addEventListener("click", function () { fileInput.click(); });
  btnUploadNew.addEventListener("click", function () { fileInput.click(); });
  btnReanalyze.addEventListener("click", function () {
    if (currentUploadFiles.length > 0) analyzeFiles(currentUploadFiles);
  });
  btnClearUpload.addEventListener("click", clearUploadedImage);

  fileInput.addEventListener("change", function () {
    if (fileInput.files && fileInput.files.length > 0) {
      analyzeFiles(fileInput.files);
    }
  });

  ["dragenter", "dragover"].forEach(function (ev) {
    stage.addEventListener(ev, function (e) {
      if (activeMode !== "upload") return;
      e.preventDefault();
      stage.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach(function (ev) {
    stage.addEventListener(ev, function (e) {
      if (activeMode !== "upload") return;
      e.preventDefault();
      stage.classList.remove("drag-over");
    });
  });
  stage.addEventListener("drop", function (e) {
    if (activeMode !== "upload") return;
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length > 0) {
      analyzeFiles(files);
    }
  });

  /* ---------- Pengaturan ---------- */
  confSlider.addEventListener("input", function () {
    confValue.textContent = confSlider.value + "%";
  });
  confSlider.addEventListener("change", function () {
    if (activeMode === "upload" && currentUploadFiles.length > 0) {
      analyzeFiles(currentUploadFiles);
    }
  });
  fruitOnlyToggle.addEventListener("change", function () {
    if (activeMode === "upload" && currentUploadFiles.length > 0) {
      analyzeFiles(currentUploadFiles);
    }
  });

  /* ---------- Modal Evaluasi Model ---------- */
  function buildTagList(label, items, cls) {
    if (!items || items.length === 0) return null;
    const group = document.createElement("div");
    group.className = "align-group";
    const lbl = document.createElement("span");
    lbl.className = "align-label";
    lbl.textContent = label + " (" + items.length + "):";
    const list = document.createElement("div");
    list.className = "tag-list";
    items.forEach(function (item) {
      const pill = document.createElement("span");
      pill.className = "tag-pill " + cls;
      pill.textContent = translateFruit(item);
      list.appendChild(pill);
    });
    group.append(lbl, list);
    return group;
  }

  async function openMetricsModal() {
    metricsModal.hidden = false;
    metricsBody.innerHTML = "";
    const loading = document.createElement("p");
    loading.className = "hint";
    loading.textContent = "Memuat laporan evaluasi...";
    metricsBody.appendChild(loading);

    try {
      const res = await fetch("/api/metrics");
      const m = await res.json();
      metricsBody.innerHTML = "";

      // 1. KPI Summary Cards
      if (m.parsed_report && m.parsed_report.summary) {
        const s = m.parsed_report.summary;
        const kpiGrid = document.createElement("div");
        kpiGrid.className = "kpi-grid";
        const kpis = [
          { lbl: "Accuracy", val: s.accuracy },
          { lbl: "Precision (Weighted)", val: s.precision },
          { lbl: "Recall (Weighted)", val: s.recall },
          { lbl: "F1-Score (Weighted)", val: s.f1_score },
        ];
        kpis.forEach(function (k) {
          const card = document.createElement("div");
          card.className = "kpi-card";
          const v = document.createElement("div");
          v.className = "kpi-val";
          v.textContent = k.val != null ? (k.val * 100).toFixed(2) + "%" : "--";
          const l = document.createElement("div");
          l.className = "kpi-lbl";
          l.textContent = k.lbl;
          card.append(v, l);
          kpiGrid.appendChild(card);
        });
        metricsBody.appendChild(kpiGrid);
      }

      // 2. Arsitektur & Keselarasan Kelas
      const arch = document.createElement("div");
      arch.className = "arch-card";
      const archTitle = document.createElement("h3");
      archTitle.textContent = "Arsitektur & Keselarasan Kelas";
      arch.appendChild(archTitle);

      const archGrid = document.createElement("div");
      archGrid.className = "arch-grid";

      const detRow = document.createElement("div");
      detRow.className = "arch-row";
      detRow.innerHTML = '<span class="k">Detektor Objek (Tahap 1)</span>';
      const detVal = document.createElement("span");
      detVal.className = "v";
      detVal.textContent =
        "YOLOv8 (" + (m.detector_source === "custom" ? "Custom" : "Pretrained") + " \u2022 " + (m.detector_class_count || 0) + " kelas)";
      detRow.appendChild(detVal);

      const clfRow = document.createElement("div");
      clfRow.className = "arch-row";
      clfRow.innerHTML = '<span class="k">Klasifikator Kesegaran (Tahap 2)</span>';
      const clfVal = document.createElement("span");
      clfVal.className = "v";
      const supCount = m.parsed_report && m.parsed_report.summary && m.parsed_report.summary.support;
      clfVal.textContent =
        "MobileNetV2 (" +
        (m.classifier_source === "custom_keras" ? "Custom Keras" : "Pretrained") +
        " \u2022 " +
        m.class_count +
        " kelas" +
        (supCount ? " \u2022 " + supCount + " citra uji" : "") +
        ")";
      clfRow.appendChild(clfVal);

      archGrid.append(detRow, clfRow);
      arch.appendChild(archGrid);

      if (m.alignment && m.alignment.target_status && m.alignment.target_status.length > 0) {
        const tWrap = document.createElement("div");
        tWrap.className = "target-table-wrap";
        const tTbl = document.createElement("table");
        tTbl.className = "target-table";
        tTbl.innerHTML =
          "<thead><tr><th>Buah Target</th><th>YOLOv8 (Deteksi)</th><th>MobileNetV2 (Kesegaran)</th><th>Status</th></tr></thead>";
        const tBody = document.createElement("tbody");

        m.alignment.target_status.forEach(function (item) {
          const tr = document.createElement("tr");

          const tdName = document.createElement("td");
          tdName.style.fontWeight = "600";
          tdName.textContent = translateFruit(item.name);

          const tdDet = document.createElement("td");
          const sDet = document.createElement("span");
          sDet.className = "status-badge " + (item.in_detector ? "ok" : "miss");
          sDet.textContent = item.in_detector ? "Tersedia" : "Belum dilatih";
          tdDet.appendChild(sDet);

          const tdClf = document.createElement("td");
          const sClf = document.createElement("span");
          sClf.className = "status-badge " + (item.in_classifier ? "ok" : "miss");
          sClf.textContent = item.in_classifier ? "Tersedia" : "Belum dilatih";
          tdClf.appendChild(sClf);

          const tdAll = document.createElement("td");
          const sAll = document.createElement("span");
          if (item.ready) {
            sAll.className = "status-badge ok";
            sAll.textContent = "Siap Penuh";
          } else if (item.in_detector || item.in_classifier) {
            sAll.className = "status-badge warn";
            sAll.textContent = "Perlu Training";
          } else {
            sAll.className = "status-badge miss";
            sAll.textContent = "Belum Ada Dataset";
          }
          tdAll.appendChild(sAll);

          tr.append(tdName, tdDet, tdClf, tdAll);
          tBody.appendChild(tr);
        });
        tTbl.appendChild(tBody);
        tWrap.appendChild(tTbl);
        arch.appendChild(tWrap);
      } else if (m.alignment) {
        const g1 = buildTagList("Didukung penuh (YOLO + MobileNetV2)", m.alignment.supported_fruits, "ok");
        const g2 = buildTagList("Hanya di MobileNetV2 (perlu YOLO custom)", m.alignment.classifier_only_fruits, "warn");
        const g3 = buildTagList("Hanya di YOLO (skor kesegaran berupa estimasi)", m.alignment.detector_only_fruits, "muted");
        if (g1) arch.appendChild(g1);
        if (g2) arch.appendChild(g2);
        if (g3) arch.appendChild(g3);
      }
      metricsBody.appendChild(arch);

      // 3. Charts
      if (m.training_history_url || m.confusion_matrix_url) {
        const charts = document.createElement("div");
        charts.className = "metrics-charts";
        if (m.training_history_url) {
          const fig = document.createElement("figure");
          fig.className = "chart-box";
          fig.style.margin = "0";
          const cap = document.createElement("figcaption");
          cap.textContent = "Grafik Accuracy & Loss (Train vs Validation)";
          const img = document.createElement("img");
          img.src = m.training_history_url;
          img.alt = "Grafik Training Accuracy dan Loss";
          fig.append(cap, img);
          charts.appendChild(fig);
        }
        if (m.confusion_matrix_url) {
          const fig = document.createElement("figure");
          fig.className = "chart-box";
          fig.style.margin = "0";
          const cap = document.createElement("figcaption");
          cap.textContent = "Confusion Matrix Data Uji (Test Set)";
          const img = document.createElement("img");
          img.src = m.confusion_matrix_url;
          img.alt = "Confusion Matrix";
          fig.append(cap, img);
          charts.appendChild(fig);
        }
        metricsBody.appendChild(charts);
      }

      // 4. Table per kelas (fallback ke <pre> jika belum ter-parse)
      if (m.parsed_report && m.parsed_report.per_class && m.parsed_report.per_class.length > 0) {
        const wrap = document.createElement("div");
        wrap.className = "metrics-table-wrap";
        const tbl = document.createElement("table");
        tbl.className = "metrics-table";

        const thead = document.createElement("thead");
        thead.innerHTML =
          "<tr><th>Kelas</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr>";
        tbl.appendChild(thead);

        const tbody = document.createElement("tbody");
        function appendMetricRow(r, isAgg) {
          const tr = document.createElement("tr");
          if (isAgg) tr.className = "agg-row";
          const tdLbl = document.createElement("td");
          tdLbl.textContent = r.label;
          tr.appendChild(tdLbl);

          [r.precision, r.recall, r.f1_score].forEach(function (val) {
            const td = document.createElement("td");
            td.textContent = (val * 100).toFixed(2) + "%";
            if (!isAgg) {
              if (val < 0.85) td.className = "low-score";
              else if (val >= 0.99) td.className = "high-score";
            }
            tr.appendChild(td);
          });

          const tdSup = document.createElement("td");
          tdSup.textContent = String(r.support);
          tr.appendChild(tdSup);
          tbody.appendChild(tr);
        }

        m.parsed_report.per_class.forEach(function (r) { appendMetricRow(r, false); });
        (m.parsed_report.aggregates || []).forEach(function (r) { appendMetricRow(r, true); });
        tbl.appendChild(tbody);
        wrap.appendChild(tbl);
        metricsBody.appendChild(wrap);
      } else if (m.report) {
        const pre = document.createElement("pre");
        pre.className = "metrics-pre";
        pre.textContent = m.report;
        metricsBody.appendChild(pre);
      } else {
        const empty = document.createElement("p");
        empty.className = "hint";
        empty.textContent = "Laporan evaluasi model kustom belum tersedia.";
        metricsBody.appendChild(empty);
      }
    } catch (err) {
      metricsBody.innerHTML = "";
      const p = document.createElement("p");
      p.className = "hint";
      p.textContent = "Gagal memuat metrik: " + err.message;
      metricsBody.appendChild(p);
    }
  }

  btnMetrics.addEventListener("click", openMetricsModal);
  btnCloseMetrics.addEventListener("click", function () { metricsModal.hidden = true; });
  metricsModal.addEventListener("click", function (e) {
    if (e.target === metricsModal) metricsModal.hidden = true;
  });

  /* ---------- Inisialisasi ---------- */
  fetch("/api/status")
    .then(function (r) { return r.json(); })
    .then(function (s) {
      if (!s.classifier_ready) {
        modelStatusChip.dataset.state = "error";
        modelStatusText.textContent = "Model belum siap";
        showError("Model belum siap. " + (s.errors || []).join(" "));
      } else if (s.yolo_ready) {
        const ready = s.target_ready_count != null ? s.target_ready_count : 0;
        const totalTarget = s.target_total_count || 5;
        modelStatusChip.dataset.state = ready === totalTarget ? "ready" : "paused";
        modelStatusText.textContent = "5 Target (" + ready + "/" + totalTarget + " siap penuh)";
        const statusLines = (s.target_status || []).map(function (it) {
          return translateFruit(it.name) + ": " + (it.ready ? "Siap Penuh" : it.in_detector ? "YOLO saja" : "Perlu Training");
        });
        modelStatusChip.title =
          "Status 5 buah target (Pisang, Mangga, Apel, Alpukat, Pepaya)\n" +
          statusLines.join(" | ");
        modeLabel.textContent = "YOLOv8 + MobileNetV2 (5 Target)";
      } else {
        modelStatusChip.dataset.state = "paused";
        modelStatusText.textContent = "Mode Klasifikasi";
        modeLabel.textContent = "Mode Cadangan (tanpa YOLO)";
      }
    })
    .catch(function () {
      modelStatusChip.dataset.state = "error";
      modelStatusText.textContent = "Server tidak terhubung";
    });

  fetch("/api/samples")
    .then(function (r) { return r.json(); })
    .then(function (data) {
      if (!data.samples || data.samples.length === 0) return;
      samplesBar.hidden = false;
      data.samples.forEach(function (sample) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-btn";
        btn.textContent = sample.title;
        btn.title = sample.description;
        btn.addEventListener("click", async function () {
          try {
            const resp = await fetch(sample.url);
            const blob = await resp.blob();
            const file = new File([blob], sample.name, { type: blob.type || "image/jpeg" });
            analyzeFiles([file]);
          } catch (err) {
            showError("Gagal memuat gambar contoh: " + err.message);
          }
        });
        samplesList.appendChild(btn);
      });
    })
    .catch(function () {});

  loadHistoryFromServer();
})();
