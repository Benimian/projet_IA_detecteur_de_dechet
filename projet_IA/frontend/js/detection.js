/* ECO VISION - DETECTION ET IMPORTATION */

const API = {
    health: "/api/health",
    analyse: "/api/analyses/detect"
};

const categoryNames = {
    cardboard: "Carton",
    glass: "Verre",
    metal: "Métal",
    paper: "Papier",
    plastic: "Plastique",
    trash: "Déchets divers"
};

const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_SIZE = 10 * 1024 * 1024;
const MAX_IMAGES = 20;               // images par lot
const REQUEST_TIMEOUT_MS = 180000;   // 3 min : le premier appel charge le modèle

const $ = id => document.getElementById(id);

const serverStatus = $("server-status");
const uploadArea = $("upload-area");
const imageInput = $("image-input");
const uploadButton = $("upload-button");
const imagePreview = $("image-preview");
const previewImage = $("preview-image");
const fileName = $("file-name");
const removeButton = $("remove-image");
const analyzeButton = $("analyze-image");
const results = $("detection-results");

let items = [];              // une entrée par image : {file, url, status, data, error}
let runId = 0;               // change à chaque nouvelle sélection : arrête un lot en cours
let lastResult = null;       // dernière réponse affichée en détail
let resultImage = null;      // image chargée pour le dessin

/* ---------- Etat du serveur et du modèle ---------- */

const MODEL_MESSAGES = {
    ready: "Modèle IA prêt",
    idle: "Chargement du modèle IA…",
    missing: "Modèle introuvable (models/best.pt)"
};

let modelTimer = null;

async function checkServer() {
    const dot = document.querySelector(".server-status .status-dot");

    try {
        const response = await fetch(API.health);
        if (!response.ok) throw new Error();

        const data = await response.json();
        serverStatus.textContent = MODEL_MESSAGES[data.model] || data.message;
        dot.style.background = data.model === "ready" ? "#1F7A4D" : "#C9A400";

        // le modèle se charge en arrière-plan : on revérifie jusqu'à ce qu'il soit prêt
        if (data.model === "idle" && !modelTimer) {
            modelTimer = setInterval(checkServer, 3000);
        }
        if (data.model !== "idle" && modelTimer) {
            clearInterval(modelTimer);
            modelTimer = null;
        }
    } catch (error) {
        serverStatus.textContent = "Serveur hors ligne";
        dot.style.background = "#B3261E";
        console.error(error);
    }
}

/* ---------- Choix des images ---------- */

function fileProblem(file) {
    if (!ALLOWED_TYPES.includes(file.type)) {
        return "format non accepté (JPG, PNG ou WEBP)";
    }
    if (file.size > MAX_SIZE) {
        return "image trop lourde (10 Mo maximum)";
    }
    return null;
}

function releaseImages() {
    items.forEach(item => URL.revokeObjectURL(item.url));
    items = [];
}

function setButtonLabel() {
    const many = items.length > 1;
    analyzeButton.textContent = many
        ? `Analyser les ${items.length} images`
        : "Analyser l'image";
}

function displayImages(fileList) {
    const files = Array.from(fileList);
    const accepted = [];
    const refused = [];

    files.forEach(file => {
        const problem = fileProblem(file);
        if (problem) refused.push(`${file.name} : ${problem}`);
        else accepted.push(file);
    });

    if (accepted.length > MAX_IMAGES) {
        refused.push(`${accepted.length - MAX_IMAGES} image(s) ignorée(s) : ` +
            `${MAX_IMAGES} images maximum par lot`);
        accepted.length = MAX_IMAGES;
    }

    if (refused.length) alert(refused.join("\n"));
    if (accepted.length === 0) return;

    runId++;
    releaseImages();
    items = accepted.map(file => ({
        file,
        url: URL.createObjectURL(file),
        status: "pending",
        data: null,
        error: null
    }));

    previewImage.src = items[0].url;
    fileName.textContent = items.length === 1
        ? items[0].file.name
        : `${items.length} images sélectionnées (${items[0].file.name}, …)`;

    imagePreview.classList.remove("hidden");
    uploadArea.classList.add("hidden");

    analyzeButton.disabled = false;
    setButtonLabel();
    showEmptyState("Aucune analyse effectuée",
        "Cliquez sur « Analyser » pour lancer la détection.");
}

function removeImages() {
    runId++;                      // arrête un lot en cours
    releaseImages();
    lastResult = null;
    resultImage = null;

    previewImage.removeAttribute("src");
    imageInput.value = "";

    imagePreview.classList.add("hidden");
    uploadArea.classList.remove("hidden");

    analyzeButton.disabled = false;
    setButtonLabel();
    showEmptyState("Aucune analyse effectuée",
        "Importez une ou plusieurs images, puis cliquez sur « Analyser ».");
}

/* ---------- Zone de résultats ---------- */

function showEmptyState(title, message) {
    results.className = "empty-state";
    results.replaceChildren();

    const heading = document.createElement("h3");
    heading.textContent = title;

    const text = document.createElement("p");
    text.textContent = message;

    results.append(heading, text);
}

function showScanning(imageUrl) {
    results.className = "result-scanning";
    results.replaceChildren();

    const frame = document.createElement("div");
    frame.className = "scan-frame";

    const img = document.createElement("img");
    img.src = imageUrl;
    img.alt = "Image en cours d'analyse";

    const line = document.createElement("span");
    line.className = "scan-line";

    frame.append(img, line);

    const text = document.createElement("p");
    text.textContent = "Analyse en cours… Au tout premier lancement, " +
        "le chargement du modèle peut prendre un moment.";

    results.append(frame, text);
}

/* ---------- Dessin des boîtes ---------- */

const colorCache = {};

function categoryColor(category) {
    if (!colorCache[category]) {
        const probe = document.createElement("span");
        probe.className = "cat-" + category;
        probe.hidden = true;
        document.body.appendChild(probe);
        colorCache[category] =
            getComputedStyle(probe).getPropertyValue("--cat").trim() || "#6B7280";
        probe.remove();
    }
    return colorCache[category];
}

function readableTextColor(hex) {
    const value = parseInt(hex.replace("#", ""), 16);
    const r = (value >> 16) & 255, g = (value >> 8) & 255, b = value & 255;
    return (0.299 * r + 0.587 * g + 0.114 * b) > 150 ? "#10261E" : "#FFFFFF";
}

function visibleDetections(threshold) {
    return lastResult.detections.filter(d => d.confidence >= threshold);
}

function drawResult(threshold) {
    const canvas = $("result-canvas");
    const ctx = canvas.getContext("2d");
    const width = resultImage.naturalWidth;
    const height = resultImage.naturalHeight;

    canvas.width = width;
    canvas.height = height;
    ctx.drawImage(resultImage, 0, 0, width, height);

    // si le serveur a vu une taille différente, on remet les boîtes à l'échelle
    const scaleX = width / lastResult.width;
    const scaleY = height / lastResult.height;

    const lineWidth = Math.max(3, width / 250);
    const fontSize = Math.max(18, Math.round(width / 35));
    ctx.font = `600 ${fontSize}px Inter, system-ui, sans-serif`;
    ctx.textBaseline = "middle";

    // de la moins sûre à la plus sûre : l'étiquette la plus fiable reste visible
    visibleDetections(threshold)
        .slice()
        .sort((a, b) => a.confidence - b.confidence)
        .forEach(det => {
        const x = det.bbox.x1 * scaleX;
        const y = det.bbox.y1 * scaleY;
        const w = (det.bbox.x2 - det.bbox.x1) * scaleX;
        const h = (det.bbox.y2 - det.bbox.y1) * scaleY;
        const color = categoryColor(det.category);

        ctx.lineWidth = lineWidth;
        ctx.strokeStyle = color;
        ctx.strokeRect(x, y, w, h);

        const label = `${categoryNames[det.category] || det.category} ` +
            `${Math.round(det.confidence * 100)}%`;
        const padding = fontSize * 0.45;
        const labelWidth = ctx.measureText(label).width + padding * 2;
        const labelHeight = fontSize + padding * 1.2;
        const labelY = y - labelHeight >= 0 ? y - labelHeight : y;

        ctx.fillStyle = color;
        ctx.fillRect(x, labelY, labelWidth, labelHeight);
        ctx.fillStyle = readableTextColor(color);
        ctx.fillText(label, x + padding, labelY + labelHeight / 2);
    });
}

/* ---------- Résumé et liste ---------- */

function renderSummary(threshold) {
    const shown = visibleDetections(threshold);
    const counts = {};
    shown.forEach(d => { counts[d.category] = (counts[d.category] || 0) + 1; });

    $("result-meta").textContent =
        `${shown.length} objet${shown.length > 1 ? "s" : ""} détecté${shown.length > 1 ? "s" : ""}` +
        ` — analyse en ${(lastResult.inference_ms / 1000).toFixed(1)} s`;

    const chips = $("summary-chips");
    chips.replaceChildren();

    Object.entries(counts).forEach(([category, count]) => {
        const chip = document.createElement("span");
        chip.className = "det-label cat-" + category;
        chip.textContent = `${categoryNames[category] || category} × ${count}`;
        chips.appendChild(chip);
    });

    const list = $("detection-list");
    list.replaceChildren();

    if (shown.length === 0) {
        const none = document.createElement("p");
        none.className = "result-none";
        none.textContent = "Aucun objet à ce seuil. Baissez le seuil de confiance.";
        list.appendChild(none);
        return;
    }

    shown.forEach(det => {
        const percent = Math.round(det.confidence * 100);

        const row = document.createElement("div");
        row.className = "bar-row cat-" + det.category;

        const label = document.createElement("div");
        label.className = "bar-label";

        const name = document.createElement("span");
        name.textContent = categoryNames[det.category] || det.category;

        const value = document.createElement("b");
        value.textContent = percent + " %";

        label.append(name, value);

        const track = document.createElement("div");
        track.className = "bar-track";

        const fill = document.createElement("div");
        fill.className = "bar-fill";
        fill.style.width = percent + "%";

        track.appendChild(fill);
        row.append(label, track);
        list.appendChild(row);
    });
}

function updateView(threshold) {
    $("threshold-value").textContent = Math.round(threshold * 100) + " %";
    drawResult(threshold);
    renderSummary(threshold);
}

function showResult(data, imageUrl, onBack = null) {
    lastResult = data;

    const minPercent = Math.round(data.confidence_threshold * 100);

    results.className = "result-layout";
    results.replaceChildren();

    if (onBack) {
        const back = document.createElement("button");
        back.type = "button";
        back.className = "btn batch-back";
        back.textContent = "← Retour au lot";
        back.addEventListener("click", onBack);
        results.appendChild(back);
    }

    // colonne de gauche : l'image avec les boîtes
    const figure = document.createElement("div");
    figure.className = "result-figure";

    const canvas = document.createElement("canvas");
    canvas.id = "result-canvas";
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "Image analysée avec les objets détectés");
    figure.appendChild(canvas);

    // colonne de droite : seuil, résumé, liste
    const side = document.createElement("div");
    side.className = "result-side";

    const thresholdRow = document.createElement("div");
    thresholdRow.className = "threshold-row";

    const thresholdLabel = document.createElement("label");
    thresholdLabel.htmlFor = "threshold";
    thresholdLabel.textContent = "Seuil de confiance : ";

    const thresholdValue = document.createElement("b");
    thresholdValue.id = "threshold-value";
    thresholdLabel.appendChild(thresholdValue);

    const slider = document.createElement("input");
    slider.type = "range";
    slider.id = "threshold";
    slider.min = String(minPercent);
    slider.max = "90";
    slider.step = "5";
    slider.value = String(minPercent);

    const hint = document.createElement("p");
    hint.className = "threshold-hint";
    hint.textContent = "Montez le seuil pour ne garder que les détections les plus sûres.";

    thresholdRow.append(thresholdLabel, slider, hint);

    const meta = document.createElement("p");
    meta.id = "result-meta";
    meta.className = "result-meta";

    const chips = document.createElement("div");
    chips.id = "summary-chips";
    chips.className = "summary-chips";

    const list = document.createElement("div");
    list.id = "detection-list";
    list.className = "detection-list";

    side.append(thresholdRow);
    if (data.classification) {
        side.appendChild(buildClassificationCard(data.classification, data.count));
    }
    side.append(meta, chips, list);
    results.append(figure, side);

    slider.addEventListener("input", () => updateView(Number(slider.value) / 100));

    // on charge l'image puis on dessine
    resultImage = new Image();
    resultImage.onload = () => updateView(Number(slider.value) / 100);
    resultImage.src = imageUrl;
}

/* ---------- Classification de l'image entière ---------- */

const CLASSIFIER_MIN_CONFIDENCE = 0.70;

function buildClassificationCard(classification, detectionCount) {
    const card = document.createElement("div");
    card.className = "classification-card cat-" + classification.category;

    const caption = document.createElement("p");
    caption.className = "classification-caption";
    caption.textContent = "Classification de l'image entière";

    const main = document.createElement("p");
    main.className = "classification-main";

    const name = document.createElement("strong");
    name.textContent = categoryNames[classification.category] || classification.category;

    const percent = document.createElement("span");
    percent.textContent = Math.round(classification.probability * 100) + " %";

    main.append(name, percent);
    card.append(caption, main);

    classification.top.slice(1).forEach(item => {
        const line = document.createElement("p");
        line.className = "classification-other";
        line.textContent = (categoryNames[item.category] || item.category) +
            " — " + Math.round(item.probability * 100) + " %";
        card.appendChild(line);
    });

    const notes = [];
    if (classification.probability < CLASSIFIER_MIN_CONFIDENCE) {
        notes.push("Confiance faible : résultat à vérifier.");
    }
    if (detectionCount === 0) {
        notes.push("Aucun objet localisé : la catégorie décrit l'image entière et peut être imprécise.");
    }
    notes.forEach(text => {
        const warning = document.createElement("p");
        warning.className = "classification-warning";
        warning.textContent = text;
        card.appendChild(warning);
    });

    return card;
}

/* ---------- Analyse d'une image (requête et erreurs) ---------- */

async function requestAnalysis(file) {
    const formData = new FormData();
    formData.append("file", file);

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    let response;
    try {
        response = await fetch(API.analyse, {
            method: "POST",
            body: formData,
            signal: controller.signal
        });
    } catch (error) {
        if (error.name === "AbortError") {
            throw new Error("L'analyse a pris trop de temps (plus de 3 minutes).");
        }
        throw new Error("Serveur injoignable. Vérifiez que le serveur est lancé.");
    } finally {
        clearTimeout(timer);
    }

    let data = null;
    try {
        data = await response.json();
    } catch (error) {
        // réponse qui n'est pas du JSON : on se rabat sur le code HTTP
    }

    if (!response.ok) {
        if (data && typeof data.detail === "string") throw new Error(data.detail);
        if (response.status === 413) throw new Error("Image trop volumineuse.");
        if (response.status === 422) throw new Error("Requête invalide.");
        throw new Error("Échec de l'analyse (erreur " + response.status + ").");
    }
    return data;
}

/* ---------- Une seule image ---------- */

async function analyseSingle() {
    const item = items[0];
    const run = runId;

    analyzeButton.disabled = true;
    analyzeButton.textContent = "Analyse en cours…";
    showScanning(item.url);

    try {
        const data = await requestAnalysis(item.file);
        if (run !== runId) return;       // l'image a été retirée entre-temps

        item.status = "done";
        item.data = data;
        showResult(data, item.url);
        analyzeButton.textContent = "Analyser à nouveau";
    } catch (error) {
        if (run !== runId) return;
        item.status = "error";
        item.error = error.message;
        showEmptyState("Analyse impossible", error.message);
        analyzeButton.textContent = "Réessayer";
        console.error(error);
    } finally {
        if (run === runId) analyzeButton.disabled = false;
    }
}

/* ---------- Plusieurs images (lot) ---------- */

const STATUS_LABELS = {
    pending: "En attente",
    running: "Analyse en cours…",
    done: "Terminée",
    error: "Échec"
};

function batchTotals() {
    const done = items.filter(item => item.status === "done");
    const failed = items.filter(item => item.status === "error");
    const objects = done.reduce((sum, item) => sum + item.data.count, 0);

    const perCategory = {};
    done.forEach(item => {
        Object.entries(item.data.summary).forEach(([category, count]) => {
            perCategory[category] = (perCategory[category] || 0) + count;
        });
    });
    return { done, failed, objects, perCategory };
}

function renderBatch() {
    const { done, failed, objects, perCategory } = batchTotals();
    const finished = done.length + failed.length;
    const running = items.some(item => item.status === "running");

    results.className = "batch";
    results.replaceChildren();

    // --- bandeau de progression et totaux ---
    const summary = document.createElement("div");
    summary.className = "batch-summary";

    const progressText = document.createElement("p");
    progressText.className = "batch-progress-text";
    progressText.textContent = running || finished < items.length
        ? `${finished} / ${items.length} images analysées`
        : `Lot terminé : ${done.length} réussie${done.length > 1 ? "s" : ""}` +
          `, ${failed.length} échec${failed.length > 1 ? "s" : ""}` +
          ` — ${objects} objet${objects > 1 ? "s" : ""} détecté${objects > 1 ? "s" : ""}`;

    const bar = document.createElement("div");
    bar.className = "batch-bar";
    const fill = document.createElement("div");
    fill.className = "batch-bar-fill";
    fill.style.width = (items.length ? finished / items.length * 100 : 0) + "%";
    bar.appendChild(fill);

    summary.append(progressText, bar);

    const chips = document.createElement("div");
    chips.className = "summary-chips";
    Object.entries(perCategory).forEach(([category, count]) => {
        const chip = document.createElement("span");
        chip.className = "det-label cat-" + category;
        chip.textContent = `${categoryNames[category] || category} × ${count}`;
        chips.appendChild(chip);
    });
    summary.appendChild(chips);

    if (!running && failed.length) {
        const retry = document.createElement("button");
        retry.type = "button";
        retry.className = "btn";
        retry.textContent = `Réessayer les ${failed.length} échec${failed.length > 1 ? "s" : ""}`;
        retry.addEventListener("click", () => runBatch(true));
        summary.appendChild(retry);
    }

    // --- une ligne par image ---
    const list = document.createElement("div");
    list.className = "batch-list";

    items.forEach(item => list.appendChild(renderBatchRow(item)));

    results.append(summary, list);
}

function renderBatchRow(item) {
    const row = document.createElement("div");
    row.className = "batch-row batch-" + item.status;

    const thumb = document.createElement("img");
    thumb.src = item.url;
    thumb.alt = "";
    thumb.addEventListener("error", () => { thumb.style.visibility = "hidden"; });

    const info = document.createElement("div");
    info.className = "batch-info";

    const name = document.createElement("strong");
    name.textContent = item.file.name;

    const status = document.createElement("span");
    status.className = "batch-status";
    status.textContent = item.status === "error"
        ? item.error
        : STATUS_LABELS[item.status];

    info.append(name, status);

    if (item.status === "done") {
        const detail = document.createElement("span");
        detail.className = "batch-detail";
        const parts = [`${item.data.count} objet${item.data.count > 1 ? "s" : ""}`];
        if (item.data.classification) {
            const c = item.data.classification;
            parts.push(`${categoryNames[c.category] || c.category} ` +
                `${Math.round(c.probability * 100)} %`);
        }
        detail.textContent = parts.join(" — ");
        info.appendChild(detail);
    }

    row.append(thumb, info);

    if (item.status === "done") {
        const actions = document.createElement("div");
        actions.className = "batch-actions";

        const view = document.createElement("button");
        view.type = "button";
        view.className = "btn";
        view.textContent = "Voir";
        view.addEventListener("click", () =>
            showResult(item.data, item.url, renderBatch));

        const pdf = document.createElement("a");
        pdf.className = "btn";
        pdf.href = `/api/analyses/${item.data.analysis_id}/report.pdf`;
        pdf.setAttribute("download", "");
        pdf.textContent = "PDF";

        actions.append(view, pdf);
        row.appendChild(actions);
    }
    return row;
}

async function runBatch(onlyFailed = false) {
    const run = runId;
    const queue = items.filter(item =>
        onlyFailed ? item.status === "error" : item.status !== "done");

    queue.forEach(item => { item.status = "pending"; item.error = null; });

    analyzeButton.disabled = true;
    analyzeButton.textContent = "Analyse en cours…";
    renderBatch();

    for (const item of queue) {
        if (run !== runId) return;       // sélection changée ou images retirées

        item.status = "running";
        renderBatch();

        try {
            item.data = await requestAnalysis(item.file);
            item.status = "done";
        } catch (error) {
            item.status = "error";
            item.error = error.message;
            console.error(item.file.name, error);
        }
        if (run !== runId) return;
        renderBatch();
    }

    analyzeButton.disabled = false;
    analyzeButton.textContent = "Analyser à nouveau";
}

function analyse() {
    if (items.length === 0) return;
    if (items.length === 1) analyseSingle();
    else runBatch(false);
}

/* ---------- Evénements ---------- */

uploadButton.addEventListener("click", () => imageInput.click());

imageInput.addEventListener("change", event => {
    if (event.target.files.length) displayImages(event.target.files);
});

analyzeButton.addEventListener("click", analyse);
removeButton.addEventListener("click", removeImages);

uploadArea.addEventListener("dragover", event => {
    event.preventDefault();
    uploadArea.classList.add("drag-over");
});

uploadArea.addEventListener("dragleave", () => {
    uploadArea.classList.remove("drag-over");
});

uploadArea.addEventListener("drop", event => {
    event.preventDefault();
    uploadArea.classList.remove("drag-over");

    if (event.dataTransfer.files.length) displayImages(event.dataTransfer.files);
});

checkServer();
