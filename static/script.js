/* DocMind — multimodal front-end logic */

function setStatus(message, kind) {
    const status = document.getElementById("status");
    const colors = { ok: "#7ccf83", busy: "#d4af37", error: "#e57373" };
    status.style.color = colors[kind] || colors.ok;
    status.innerText = message;
}

function makeChip(text) {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.innerText = text;
    return chip;
}

function renderStats(counts) {
    const stats = document.getElementById("stats");
    stats.innerHTML = "";
    if (!counts) return;
    stats.appendChild(makeChip(`${counts.text || 0} text chunks`));
    stats.appendChild(makeChip(`${counts.table || 0} table chunks`));
    stats.appendChild(makeChip(`${counts.image || 0} images / diagrams`));
}

/* ---------- upload with progress + cancel ---------- */

const $ = (id) => document.getElementById(id);

let currentUpload = null;  // { id, xhr, pollTimer, cancelled }

function newUploadId() {
    if (window.crypto && crypto.randomUUID) {
        return crypto.randomUUID();
    }
    return Date.now().toString(36) + Math.random().toString(36).slice(2);
}

function setProgress(percent, label, indeterminate) {
    const bar = $("progress-bar");
    bar.classList.toggle("indeterminate", !!indeterminate);
    bar.style.width = indeterminate ? "" : `${Math.max(0, Math.min(100, percent))}%`;
    $("progress-label").innerText = label;
}

/* While a document uploads / is analyzed, nothing else can be done: no messaging,
   no second upload — the only available action is Cancel. */
function lockInterface(locked) {
    $("pdf-file").disabled = locked;
    $("upload-btn").disabled = locked;
    document.querySelectorAll(".example").forEach(function (button) {
        button.disabled = locked;
    });
    $("lock-note").style.display = locked ? "block" : "none";

    if (locked) {
        $("question").disabled = true;
        $("ask-btn").disabled = true;
        $("question").placeholder = "Messaging is paused while the document uploads...";
    }
}

function finishUpload(upload) {
    if (upload.pollTimer) {
        clearInterval(upload.pollTimer);
    }
    window.onbeforeunload = null;
    $("upload-progress").style.display = "none";
    $("upload-btn").innerText = "Upload & Analyze";
    lockInterface(false);
    currentUpload = null;
}

function startPolling(upload) {
    // Step 2: the server is reading pages and describing images — ask it how far along it is
    upload.pollTimer = setInterval(async function () {
        try {
            const response = await fetch("/progress");
            const p = await response.json();
            if (!p || !p.active || upload.cancelled) {
                return;
            }
            const stage = p.stage || "Analyzing...";
            if (p.total > 0) {
                setProgress((p.current / p.total) * 100, `Step 2 of 2 — ${stage}`, false);
            } else {
                setProgress(0, `Step 2 of 2 — ${stage}`, true);
            }
        } catch (error) {
            /* a missed poll is harmless */
        }
    }, 800);
}

function uploadFile() {
    if (currentUpload) {
        return;
    }

    const fileInput = $("pdf-file");

    if (fileInput.files.length === 0) {
        setStatus("⚠️ Please choose a file first.", "error");
        return;
    }

    const file = fileInput.files[0];
    const upload = { id: newUploadId(), xhr: new XMLHttpRequest(), pollTimer: null, cancelled: false };
    currentUpload = upload;

    // Reset the previous document's UI and lock everything except Cancel
    $("stats").innerHTML = "";
    $("answer-box").style.display = "none";
    setStatus("", "ok");
    $("progress-file").innerText = `📄 ${file.name}`;
    $("upload-progress").style.display = "block";
    $("cancel-btn").disabled = false;
    $("upload-btn").innerText = "Uploading...";
    lockInterface(true);
    setProgress(0, "Step 1 of 2 — Uploading 0%", false);

    // Warn before closing the tab mid-upload
    window.onbeforeunload = function () {
        return "Your document is still being processed.";
    };

    const formData = new FormData();
    formData.append("file", file);
    formData.append("upload_id", upload.id);

    const xhr = upload.xhr;
    xhr.open("POST", "/upload");

    // Step 1: bytes travelling to the server
    xhr.upload.onprogress = function (event) {
        if (event.lengthComputable && !upload.cancelled) {
            const percent = (event.loaded / event.total) * 100;
            setProgress(percent, `Step 1 of 2 — Uploading ${Math.round(percent)}%`, false);
        }
    };

    // Step 2 begins once the whole file has arrived
    xhr.upload.onload = function () {
        if (upload.cancelled) {
            return;
        }
        setProgress(0, "Step 2 of 2 — Starting analysis...", true);
        startPolling(upload);
    };

    xhr.onload = function () {
        let data = {};
        try {
            data = JSON.parse(xhr.responseText) || {};
        } catch (error) {
            /* non-JSON error page */
        }

        finishUpload(upload);

        if (upload.cancelled || data.cancelled) {
            setStatus("🚫 Upload cancelled. Upload a PDF to start again.", "error");
            return;
        }

        if (xhr.status < 200 || xhr.status >= 300) {
            setStatus(`❌ ${data.message || "Upload failed. Check the console and try again."}`, "error");
            return;
        }

        setStatus(`✅ ${data.message || "Document analyzed."}`, "ok");
        renderStats(data.counts);

        $("question").disabled = false;
        $("question").placeholder = "What would you like to know?";
        $("ask-btn").disabled = false;
        $("question").focus();
    };

    xhr.onerror = function () {
        finishUpload(upload);
        setStatus("❌ Upload failed. Check the console and try again.", "error");
    };

    xhr.onabort = function () {
        finishUpload(upload);
        setStatus("🚫 Upload cancelled. Upload a PDF to start again.", "error");
    };

    xhr.send(formData);
}

async function cancelUpload() {
    const upload = currentUpload;
    if (!upload || upload.cancelled) {
        return;
    }

    upload.cancelled = true;
    $("cancel-btn").disabled = true;
    setProgress(0, "Cancelling...", true);

    // Tell the server first so it stops indexing, then drop the connection
    try {
        await fetch("/cancel", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ upload_id: upload.id })
        });
    } catch (error) {
        console.error(error);
    }

    upload.xhr.abort();
}

/* ---------- rendering helpers for an answer ---------- */

function renderImages(images) {
    const gallery = document.getElementById("gallery");
    gallery.innerHTML = "";

    if (!Array.isArray(images)) {
        return;
    }

    images.forEach(function (img) {
        // Skip malformed entries instead of rendering broken images
        if (!img || !img.url) {
            return;
        }

        const figure = document.createElement("figure");
        figure.className = "figure-card";

        const link = document.createElement("a");
        link.href = img.url;
        link.target = "_blank";
        link.rel = "noopener";

        const el = document.createElement("img");
        el.src = img.url;
        el.alt = img.page != null ? `Diagram or image from page ${img.page}` : "Diagram or image from the document";
        link.appendChild(el);

        const caption = document.createElement("figcaption");
        const text = (typeof img.caption === "string" ? img.caption : "").trim();
        const pageLabel = img.page != null ? `Page ${img.page}` : "Page ?";
        caption.innerText = `${pageLabel} — ` + (text.length > 220 ? text.slice(0, 220) + "…" : text);

        figure.appendChild(link);
        figure.appendChild(caption);
        gallery.appendChild(figure);
    });
}

function renderSources(sources) {
    const box = document.getElementById("sources");
    box.innerHTML = "";

    if (!Array.isArray(sources)) {
        return;
    }

    sources.forEach(function (source) {
        if (!source) {
            return;
        }
        const type = typeof source.type === "string" ? source.type : "";
        const badge = document.createElement("span");
        badge.className = type ? `source-badge ${type}` : "source-badge";
        const pageLabel = source.page != null ? `Page ${source.page}` : "Page ?";
        badge.innerText = type ? `${pageLabel} · ${type}` : pageLabel;
        box.appendChild(badge);
    });
}

/* HyDE (Hypothetical Document Embeddings) is used by the backend only as an internal
   retrieval aid. The text it generates is NOT evidence from the PDF, so it is never
   read from the response or shown to the user. This static note replaces it. */
const HYDE_NOTE =
    "HyDE is an internal retrieval technique that helps the system find relevant passages. " +
    "Anything it generates is only used for searching, is not shown here, and does not " +
    "represent information extracted from your PDF.";

function renderDetails(data) {
    const detailsText = document.getElementById("details-text");
    const extraDetails = document.getElementById("extra-details");
    const resolvedQueryText = document.getElementById("resolved-query-text");
    const hydeText = document.getElementById("hyde-text");
    const faithfulnessText = document.getElementById("faithfulness-text");
    const chunksList = document.getElementById("chunks-list");

    detailsText.innerHTML = "";

    if (data.used_retrieval === false) {
        detailsText.innerText = "No document retrieval was needed for this message.";
        extraDetails.style.display = "none";
        return;
    }

    if (!data.used_retrieval) {
        // Field missing or null: nothing reliable to report about retrieval
        extraDetails.style.display = "none";
        return;
    }

    // Faithfulness summary line with a coloured pill.
    // Only an explicit YES counts as supported; anything else is never shown as a success.
    const faithfulness = typeof data.faithfulness === "string" ? data.faithfulness.trim() : "";
    const upper = faithfulness.toUpperCase();
    const verdict = /^YES\b/.test(upper) ? "ok"
                  : /^NO\b/.test(upper) ? "warn" : null;

    const label = document.createElement("span");
    label.innerText = "Faithfulness check:";
    detailsText.appendChild(label);

    const pill = document.createElement("span");
    pill.className = "faith-pill " + (verdict || "");
    if (verdict === "ok") {
        pill.innerText = "Supported by the document";
    } else if (verdict === "warn") {
        pill.innerText = "Possibly unsupported";
    } else if (faithfulness.toLowerCase() === "skipped") {
        pill.innerText = "Not checked";
    } else if (faithfulness === "") {
        pill.innerText = "No verdict available";
    } else {
        pill.innerText = "Unclear: " + faithfulness.slice(0, 40);
    }
    detailsText.appendChild(pill);

    if (resolvedQueryText) {
        resolvedQueryText.innerText = typeof data.resolved_query === "string" ? data.resolved_query : "";
    }
    if (hydeText) {
        hydeText.innerText = HYDE_NOTE;
    }
    if (faithfulnessText) {
        faithfulnessText.innerText = faithfulness || "No verdict available";
    }

    chunksList.innerHTML = "";
    const chunks = Array.isArray(data.top_chunks) ? data.top_chunks : [];
    chunks.forEach(function (chunk, index) {
        const chunkDiv = document.createElement("div");
        chunkDiv.className = "chunk";
        chunkDiv.innerText = `Chunk ${index + 1}: ${chunk == null ? "" : String(chunk)}`;
        chunksList.appendChild(chunkDiv);
    });

    extraDetails.style.display = "block";
}

async function askQuestion() {
    const questionInput = document.getElementById("question");
    const askBtn = document.getElementById("ask-btn");
    const question = questionInput.value;

    if (question.trim() === "") {
        return;
    }

    const answerBox = document.getElementById("answer-box");
    const answerText = document.getElementById("answer-text");
    const detailsText = document.getElementById("details-text");
    const extraDetails = document.getElementById("extra-details");

    answerText.innerText = "Thinking...";
    answerBox.style.display = "block";
    detailsText.innerText = "";
    extraDetails.style.display = "none";
    document.getElementById("gallery").innerHTML = "";
    document.getElementById("sources").innerHTML = "";

    askBtn.disabled = true;
    $("upload-btn").disabled = true;
    answerBox.scrollIntoView({ behavior: "smooth", block: "nearest" });

    try {
        const response = await fetch("/ask", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ question: question })
        });

        const data = (await response.json()) || {};

        // The displayed answer always comes from the backend's `answer` field.
        const answer = typeof data.answer === "string" ? data.answer.trim() : "";
        if (answer) {
            answerText.innerText = data.answer;
        } else if (!response.ok) {
            answerText.innerText = "Something went wrong while getting the answer.";
        } else {
            answerText.innerText = "No answer was returned.";
        }

        renderImages(data.images);
        renderSources(data.sources);
        renderDetails(data);

    } catch (error) {
        console.error(error);
        answerText.innerText = "Something went wrong while getting the answer.";
    } finally {
        askBtn.disabled = false;
        if (!currentUpload) {
            $("upload-btn").disabled = false;
        }
    }
}

/* ---------- small UX extras ---------- */

document.addEventListener("DOMContentLoaded", function () {
    // Press Enter to ask
    document.getElementById("question").addEventListener("keydown", function (event) {
        if (event.key === "Enter") {
            askQuestion();
        }
    });

    // Example chips fill the question box (and ask, once a document is loaded)
    document.querySelectorAll(".example").forEach(function (button) {
        button.addEventListener("click", function () {
            const questionInput = document.getElementById("question");
            questionInput.value = button.dataset.q;
            if (!questionInput.disabled) {
                askQuestion();
            } else {
                setStatus("⚠️ Upload a document first, then ask your question.", "error");
            }
        });
    });
});