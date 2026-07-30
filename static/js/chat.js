/**
 * GovScheme AI — Chat Frontend Logic
 * Handles message sending, response rendering, source cards,
 * confidence badges, typing indicators, and suggestion chips.
 */

// ── State ────────────────────────────────────────────────────────────
const state = {
    isProcessing: false,
    chatHistory: [],
    welcomeVisible: true,
};

// ── DOM References ───────────────────────────────────────────────────
const messagesArea = document.getElementById("messagesArea");
const welcomeSection = document.getElementById("welcomeSection");
const queryInput = document.getElementById("queryInput");
const sendBtn = document.getElementById("sendBtn");
const modelBadge = document.getElementById("modelBadge");
const modelName = document.getElementById("modelName");
const schemeCount = document.getElementById("schemeCount");
const suggestionChips = document.querySelectorAll(".chip");

// ── Initialization ──────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    initializeApp();
    setupEventListeners();
    setupVoiceInput();
    setupRecommender();
});

async function initializeApp() {
    // Fetch system health
    try {
        const res = await fetch("/api/health");
        const data = await res.json();

        if (data.components) {
            const ollama = data.components.ollama;
            const dot = document.querySelector(".badge-dot");

            if (ollama && ollama.available) {
                modelName.textContent = "Llama 3 (Ollama)";
                dot.classList.add("active");
            } else {
                modelName.textContent = "Template Engine";
                dot.style.background = "var(--confidence-medium)";
            }

            const faiss = data.components.faiss_index;
            if (faiss) {
                schemeCount.textContent = faiss.vectors || "–";
            }
        }
    } catch (e) {
        modelName.textContent = "Connecting...";
    }

    // Fetch scheme count
    try {
        const res = await fetch("/api/schemes");
        const data = await res.json();
        if (data.count) {
            schemeCount.textContent = data.count;
        }
    } catch (e) {
        // Silently fail
    }
}

function setupEventListeners() {
    // Send button
    sendBtn.addEventListener("click", handleSend);

    // Enter key
    queryInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSend();
        }
    });

    // Auto-resize textarea
    queryInput.addEventListener("input", autoResize);

    // Suggestion chips
    suggestionChips.forEach((chip) => {
        chip.addEventListener("click", () => {
            const query = chip.getAttribute("data-query");
            queryInput.value = query;
            autoResize();
            handleSend();
        });
    });
}

// ── Auto-resize textarea ─────────────────────────────────────────────
function autoResize() {
    queryInput.style.height = "auto";
    queryInput.style.height = Math.min(queryInput.scrollHeight, 120) + "px";
}

// ── Send Message ─────────────────────────────────────────────────────
async function handleSend() {
    const query = queryInput.value.trim();
    if (!query || state.isProcessing) return;

    state.isProcessing = true;
    sendBtn.disabled = true;

    // Hide welcome section
    if (state.welcomeVisible) {
        welcomeSection.style.display = "none";
        state.welcomeVisible = false;
    }

    // Add user message
    addMessage("user", query);

    // Clear input
    queryInput.value = "";
    queryInput.style.height = "auto";

    // Show typing indicator
    const typingEl = showTypingIndicator();
    const selectedLang = document.getElementById("langSelect") ? document.getElementById("langSelect").value : "auto";

    try {
        const res = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message: query, lang: selectedLang }),
        });

        const data = await res.json();

        // Remove typing indicator
        removeTypingIndicator(typingEl);

        if (data.error && !data.answer) {
            addMessage("bot", "Sorry, I encountered an error. Please try again.", {
                confidence: { level: "low", score: 0 },
            });
        } else {
            addMessage("bot", data.answer || data.error, {
                confidence: data.confidence,
                sources: data.sources,
                metadata: data.metadata,
                query: query,
            });
        }
    } catch (error) {
        removeTypingIndicator(typingEl);
        addMessage(
            "bot",
            "Sorry, I couldn't connect to the server. Please make sure the server is running.",
            { confidence: { level: "low", score: 0 } }
        );
    }

    state.isProcessing = false;
    sendBtn.disabled = false;
    queryInput.focus();
}

// ── Add Message to UI ────────────────────────────────────────────────
function addMessage(type, text, extra = {}) {
    const messageDiv = document.createElement("div");
    messageDiv.className = `message ${type}`;

    // Avatar
    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.textContent = type === "user" ? "👤" : "🤖";

    // Content wrapper
    const content = document.createElement("div");
    content.className = "message-content";

    // Bubble
    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.innerHTML = type === "bot" ? formatBotResponse(text) : escapeHtml(text);

    content.appendChild(bubble);

    // Bot-specific extras
    if (type === "bot" && extra.confidence) {
        // Metadata bar
        const metaBar = document.createElement("div");
        metaBar.className = "message-meta";

        // Confidence badge
        const level = extra.confidence.level || "low";
        const score = extra.confidence.score || 0;
        const badge = document.createElement("span");
        badge.className = `confidence-badge ${level}`;
        badge.innerHTML = `${getConfidenceIcon(level)} ${level} (${(score * 100).toFixed(0)}%)`;
        metaBar.appendChild(badge);

        // Speaker button for Text-to-Speech
        const speakerBtn = document.createElement("button");
        speakerBtn.className = "speaker-btn";
        speakerBtn.innerHTML = "🔊";
        speakerBtn.title = "Listen to response";
        speakerBtn.addEventListener("click", () => {
            speakText(text, extra.metadata ? extra.metadata.detected_language : "en", speakerBtn);
        });
        metaBar.appendChild(speakerBtn);

        // Processing time
        if (extra.metadata && extra.metadata.processing_time_ms) {
            const timeMeta = document.createElement("span");
            timeMeta.className = "meta-tag";
            timeMeta.textContent = `⏱️ ${extra.metadata.processing_time_ms}ms`;
            metaBar.appendChild(timeMeta);
        }

        // Language detected
        if (extra.metadata && extra.metadata.detected_language) {
            const langMap = { en: "English", hi: "Hindi", hinglish: "Hinglish" };
            const langMeta = document.createElement("span");
            langMeta.className = "meta-tag";
            langMeta.textContent = `🌐 ${langMap[extra.metadata.detected_language] || extra.metadata.detected_language}`;
            metaBar.appendChild(langMeta);
        }

        // Intent
        if (extra.metadata && extra.metadata.intent) {
            const intentMeta = document.createElement("span");
            intentMeta.className = "meta-tag";
            intentMeta.textContent = `🎯 ${capitalizeFirst(extra.metadata.intent)}`;
            metaBar.appendChild(intentMeta);
        }

        // Model used
        if (extra.metadata && extra.metadata.model_used) {
            const modelMeta = document.createElement("span");
            modelMeta.className = "meta-tag";
            modelMeta.textContent = `🤖 ${extra.metadata.model_used}`;
            metaBar.appendChild(modelMeta);
        }

        content.appendChild(metaBar);

        // Source cards
        if (extra.sources && extra.sources.length > 0) {
            const sourcesSection = createSourcesSection(extra.sources);
            content.appendChild(sourcesSection);
        }

        // Warnings
        if (extra.metadata && extra.metadata.warnings && extra.metadata.warnings.length > 0) {
            const warningsDiv = document.createElement("div");
            warningsDiv.className = "warnings-section";
            extra.metadata.warnings.forEach((warning) => {
                const item = document.createElement("div");
                item.className = "warning-item";
                item.textContent = warning;
                warningsDiv.appendChild(item);
            });
            content.appendChild(warningsDiv);
        }

        // Feedback buttons
        const feedbackDiv = createFeedbackButtons(extra.query || "");
        content.appendChild(feedbackDiv);
    }

    messageDiv.appendChild(avatar);
    messageDiv.appendChild(content);
    messagesArea.appendChild(messageDiv);

    // Scroll to bottom
    scrollToBottom();

    // Save to history
    state.chatHistory.push({ type, text, extra });
}

// ── Create Sources Section ───────────────────────────────────────────
function createSourcesSection(sources) {
    const section = document.createElement("div");
    section.className = "sources-section";

    // Toggle button
    const toggle = document.createElement("button");
    toggle.className = "sources-toggle";
    toggle.innerHTML = `📚 ${sources.length} Source${sources.length > 1 ? "s" : ""} <span class="arrow">▼</span>`;

    // Source list
    const list = document.createElement("div");
    list.className = "sources-list hidden";

    sources.forEach((source) => {
        const card = document.createElement("div");
        card.className = "source-card";

        card.innerHTML = `
            <span class="source-icon">${source.icon || "📋"}</span>
            <div class="source-details">
                <div class="source-name">${escapeHtml(source.scheme_name)}</div>
                <div class="source-meta">
                    ${source.source_file ? `File: ${escapeHtml(source.source_file)}` : ""}
                    ${source.page_number ? ` · Page ${source.page_number}` : ""}
                    ${source.category ? ` · ${escapeHtml(source.category)}` : ""}
                </div>
            </div>
            ${source.relevance_score ? `<span class="source-score">${(source.relevance_score).toFixed(2)}</span>` : ""}
            ${source.url ? `<a href="${escapeHtml(source.url)}" target="_blank" rel="noopener" class="source-link">🔗 Visit</a>` : ""}
        `;

        list.appendChild(card);
    });

    toggle.addEventListener("click", () => {
        list.classList.toggle("hidden");
        toggle.classList.toggle("expanded");
    });

    section.appendChild(toggle);
    section.appendChild(list);
    return section;
}

// ── Create Feedback Buttons ──────────────────────────────────────────
function createFeedbackButtons(query) {
    const div = document.createElement("div");
    div.className = "feedback-buttons";

    const helpfulBtn = document.createElement("button");
    helpfulBtn.className = "feedback-btn";
    helpfulBtn.textContent = "👍 Helpful";
    helpfulBtn.addEventListener("click", () => {
        submitFeedback("helpful", query);
        helpfulBtn.classList.add("selected");
        notHelpfulBtn.disabled = true;
    });

    const notHelpfulBtn = document.createElement("button");
    notHelpfulBtn.className = "feedback-btn";
    notHelpfulBtn.textContent = "👎 Not helpful";
    notHelpfulBtn.addEventListener("click", () => {
        submitFeedback("not_helpful", query);
        notHelpfulBtn.classList.add("selected");
        helpfulBtn.disabled = true;
    });

    div.appendChild(helpfulBtn);
    div.appendChild(notHelpfulBtn);
    return div;
}

// ── Submit Feedback ──────────────────────────────────────────────────
async function submitFeedback(type, query) {
    try {
        await fetch("/api/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ type, query }),
        });
    } catch (e) {
        // Silently fail
    }
}

// ── Typing Indicator ─────────────────────────────────────────────────
function showTypingIndicator() {
    const typingDiv = document.createElement("div");
    typingDiv.className = "typing-indicator";
    typingDiv.id = "typingIndicator";

    typingDiv.innerHTML = `
        <div class="message-avatar" style="background: rgba(6, 182, 212, 0.12); border: 1px solid rgba(6, 182, 212, 0.2);">🤖</div>
        <div class="typing-dots">
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
        </div>
    `;

    messagesArea.appendChild(typingDiv);
    scrollToBottom();
    return typingDiv;
}

function removeTypingIndicator(el) {
    if (el && el.parentNode) {
        el.parentNode.removeChild(el);
    }
}

// ── Format Bot Response ──────────────────────────────────────────────
function formatBotResponse(text) {
    if (!text) return "<em>No response received.</em>";

    let formatted = escapeHtml(text);

    // Bold text: **text**
    formatted = formatted.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

    // Parse markdown tables
    if (formatted.includes("|")) {
        const lines = formatted.split("\n");
        let inTable = false;
        let tableHtml = "";
        let newLines = [];
        
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i].trim();
            if (line.startsWith("|") && line.endsWith("|")) {
                if (line.includes("---") || line.includes("---:")) {
                    continue;
                }
                const cells = line.split("|").slice(1, -1).map(c => c.trim());
                if (!inTable) {
                    inTable = true;
                    tableHtml = '<div class="table-container" style="overflow-x:auto; margin:12px 0;"><table style="width:100%; border-collapse:collapse; background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.06); border-radius:8px;"><thead><tr style="border-bottom:2px solid rgba(255,255,255,0.1);">';
                    cells.forEach(c => {
                        tableHtml += `<th style="padding:10px 14px; text-align:left; font-size:0.8rem; font-weight:600; color:var(--text-primary);">${c}</th>`;
                    });
                    tableHtml += "</tr></thead><tbody>";
                } else {
                    tableHtml += '<tr style="border-bottom:1px solid rgba(255,255,255,0.04);">';
                    cells.forEach(c => {
                        tableHtml += `<td style="padding:10px 14px; font-size:0.8rem; color:var(--text-secondary);">${c}</td>`;
                    });
                    tableHtml += "</tr>";
                }
            } else {
                if (inTable) {
                    inTable = false;
                    tableHtml += "</tbody></table></div>";
                    newLines.push(tableHtml);
                }
                newLines.push(lines[i]);
            }
        }
        if (inTable) {
            tableHtml += "</tbody></table></div>";
            newLines.push(tableHtml);
        }
        formatted = newLines.join("\n");
    }

    // Bullet points: • or -
    formatted = formatted.replace(/^[•\-]\s+(.+)$/gm, "<li>$1</li>");
    formatted = formatted.replace(/(<li>.*<\/li>)/gs, "<ul>$1</ul>");
    // Clean up nested ul tags
    formatted = formatted.replace(/<\/ul>\s*<ul>/g, "");

    // Line breaks
    formatted = formatted.replace(/\n\n/g, "</p><p>");
    formatted = formatted.replace(/\n/g, "<br>");

    // Wrap in paragraph if not already
    if (!formatted.startsWith("<p>") && !formatted.startsWith("<ul>") && !formatted.startsWith("<div class=\"table-container\"")) {
        formatted = `<p>${formatted}</p>`;
    }

    // Clean empty paragraphs
    formatted = formatted.replace(/<p>\s*<\/p>/g, "");

    return formatted;
}

// ── Helpers ──────────────────────────────────────────────────────────
function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}

function capitalizeFirst(str) {
    return str.charAt(0).toUpperCase() + str.slice(1);
}

function getConfidenceIcon(level) {
    const icons = { high: "🟢", medium: "🟡", low: "🔴" };
    return icons[level] || "⚪";
}

function scrollToBottom() {
    requestAnimationFrame(() => {
        messagesArea.scrollTop = messagesArea.scrollHeight;
    });
}

// ── Toast Notification Helper ──────────────────────────────────────────
function showToast(message, type = "info", duration = 4000) {
    let container = document.getElementById("toastContainer");
    if (!container) {
        container = document.createElement("div");
        container.id = "toastContainer";
        container.className = "toast-container";
        document.body.appendChild(container);
    }
    
    const toast = document.createElement("div");
    toast.className = `toast toast-${type}`;
    
    const icons = {
        error: "⚠️",
        warning: "🎙️",
        info: "ℹ️",
        success: "✓"
    };
    
    toast.innerHTML = `<span>${icons[type] || "ℹ️"}</span> <span>${message}</span>`;
    container.appendChild(toast);
    
    requestAnimationFrame(() => {
        toast.classList.add("show");
    });
    
    setTimeout(() => {
        toast.classList.remove("show");
        setTimeout(() => {
            if (toast.parentNode) {
                toast.parentNode.removeChild(toast);
            }
        }, 300);
    }, duration);
}

// ── Voice Input & Output Setup ───────────────────────────────────────
let recognition = null;
let activeSpeakerBtn = null;
let isListening = false;
let isFallbackRecorderMode = false;
let mediaStream = null;
let mediaRecorder = null;
let recordedAudioChunks = [];

async function startFallbackMediaRecorder(selectedLang) {
    const micBtn = document.getElementById("micBtn");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showToast("Microphone access is not supported by your browser.", "error");
        return;
    }
    
    try {
        mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        
        let mimeType = "";
        if (typeof MediaRecorder !== "undefined") {
            if (MediaRecorder.isTypeSupported("audio/webm;codecs=opus")) {
                mimeType = "audio/webm;codecs=opus";
            } else if (MediaRecorder.isTypeSupported("audio/webm")) {
                mimeType = "audio/webm";
            } else if (MediaRecorder.isTypeSupported("audio/mp4")) {
                mimeType = "audio/mp4";
            } else if (MediaRecorder.isTypeSupported("audio/ogg")) {
                mimeType = "audio/ogg";
            }
        }
        
        const options = mimeType ? { mimeType } : {};
        mediaRecorder = new MediaRecorder(mediaStream, options);
        recordedAudioChunks = [];
        
        mediaRecorder.ondataavailable = (event) => {
            if (event.data && event.data.size > 0) {
                recordedAudioChunks.push(event.data);
            }
        };
        
        mediaRecorder.onstop = async () => {
            await processAndUploadAudio(selectedLang, mimeType || "audio/webm");
        };
        
        mediaRecorder.start(250);
        
        isListening = true;
        isFallbackRecorderMode = true;
        micBtn.classList.add("listening");
        micBtn.title = "Recording... Click mic when done to send";
        queryInput.placeholder = "Listening (Brave Voice Mode)... Speak now";
        showToast("Recording audio... Click mic when done speaking", "info", 3000);
        
    } catch (err) {
        console.error("[Voice Fallback] Microphone access error:", err);
        showToast("Microphone access blocked or unavailable: " + err.message, "error");
    }
}

function stopFallbackMediaRecorder() {
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
        try {
            mediaRecorder.stop();
        } catch (e) {
            console.warn("[Voice Fallback] MediaRecorder stop error:", e);
        }
    }
    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }
}

async function processAndUploadAudio(selectedLang, mimeType) {
    const micBtn = document.getElementById("micBtn");
    isListening = false;
    isFallbackRecorderMode = false;
    micBtn.classList.remove("listening");
    micBtn.title = "Start voice typing";
    queryInput.placeholder = "Transcribing voice on server...";
    
    showToast("Transcribing speech...", "info", 3000);
    
    const audioBlob = new Blob(recordedAudioChunks, { type: mimeType });
    if (audioBlob.size < 500) {
        showToast("No speech audio captured. Please try speaking again.", "warning");
        queryInput.placeholder = "Ask about any government scheme... (English or Hindi)";
        return;
    }
    
    const formData = new FormData();
    formData.append("audio", audioBlob, "recording.webm");
    formData.append("language", selectedLang);
    
    try {
        const response = await fetch("/api/transcribe", {
            method: "POST",
            body: formData
        });
        const data = await response.json();
        
        if (data.status === "success" && data.transcript) {
            queryInput.value = data.transcript;
            autoResize();
            showToast("Voice transcribed successfully!", "success", 2000);
            setTimeout(() => {
                handleSend();
            }, 600);
        } else {
            showToast(data.error || "Could not understand audio. Please speak clearly.", "warning");
            queryInput.placeholder = "Ask about any government scheme... (English or Hindi)";
        }
    } catch (err) {
        console.error("[Voice API] Transcription error:", err);
        showToast("Voice transcription server error.", "error");
        queryInput.placeholder = "Ask about any government scheme... (English or Hindi)";
    }
}

function setupVoiceInput() {
    const micBtn = document.getElementById("micBtn");
    if (!micBtn) return;
    
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    
    micBtn.addEventListener("click", () => {
        const selectedLang = document.getElementById("langSelect") ? document.getElementById("langSelect").value : "auto";

        // Handle active fallback recorder toggle
        if (isFallbackRecorderMode) {
            stopFallbackMediaRecorder();
            return;
        }

        if (isListening && recognition) {
            try {
                recognition.stop();
            } catch (e) {
                console.warn("[Voice] Stop error:", e);
            }
            return;
        }

        if (!SpeechRecognition) {
            // Native API missing, use fallback recorder directly
            startFallbackMediaRecorder(selectedLang);
            return;
        }
        
        try {
            if (!recognition) {
                recognition = new SpeechRecognition();
                recognition.continuous = false;
                recognition.interimResults = true;
                
                recognition.onstart = () => {
                    isListening = true;
                    micBtn.classList.add("listening");
                    micBtn.title = "Listening... Click to stop";
                    queryInput.placeholder = "Listening... Speak your query clearly";
                    showToast("Listening... Speak now", "info", 2000);
                };
                
                recognition.onresult = (event) => {
                    let finalTranscript = "";
                    let interimTranscript = "";
                    for (let i = event.resultIndex; i < event.results.length; ++i) {
                        if (event.results[i].isFinal) {
                            finalTranscript += event.results[i][0].transcript;
                        } else {
                            interimTranscript += event.results[i][0].transcript;
                        }
                    }
                    
                    const fullSpeech = (finalTranscript + " " + interimTranscript).trim();
                    if (fullSpeech) {
                        queryInput.value = fullSpeech;
                        autoResize();
                    }
                };
                
                recognition.onend = () => {
                    if (isFallbackRecorderMode) return;
                    isListening = false;
                    micBtn.classList.remove("listening");
                    micBtn.title = "Start voice typing";
                    queryInput.placeholder = "Ask about any government scheme... (English or Hindi)";
                    
                    const spokenText = queryInput.value.trim();
                    if (spokenText) {
                        showToast("Speech captured!", "success", 1500);
                        setTimeout(() => {
                            handleSend();
                        }, 600);
                    }
                };
                
                recognition.onerror = (event) => {
                    isListening = false;
                    micBtn.classList.remove("listening");
                    micBtn.title = "Start voice typing";
                    queryInput.placeholder = "Ask about any government scheme... (English or Hindi)";
                    
                    console.error("[Voice] Speech recognition error:", event.error);
                    
                    if (event.error === "network" || event.error === "service-not-allowed") {
                        showToast("Browser speech service blocked (Brave/Chromium network). Switching to server voice mode...", "warning", 3500);
                        setTimeout(() => {
                            startFallbackMediaRecorder(selectedLang);
                        }, 400);
                        return;
                    }
                    
                    const errorMessages = {
                        "not-allowed": "Microphone permission denied. Please allow microphone access in your browser settings.",
                        "permission-denied": "Microphone access blocked by browser.",
                        "no-speech": "No speech detected. Please try again.",
                        "audio-capture": "No microphone found or mic is being used by another application."
                    };
                    
                    const msg = errorMessages[event.error] || `Voice input error: ${event.error}`;
                    if (event.error !== "aborted") {
                        showToast(msg, event.error === "no-speech" ? "warning" : "error", 4000);
                    }
                };
            }
            
            const locales = {
                auto: "en-IN", en: "en-IN", hi: "hi-IN", mr: "mr-IN", gu: "gu-IN",
                pa: "pa-IN", bn: "bn-IN", ta: "ta-IN", te: "te-IN", kn: "kn-IN", ml: "ml-IN"
            };
            recognition.lang = locales[selectedLang] || "en-IN";
            recognition.start();
            
        } catch (err) {
            console.warn("[Voice] Native recognition start error, switching to fallback:", err);
            startFallbackMediaRecorder(selectedLang);
        }
    });
}

function speakText(text, langCode, buttonEl) {
    if (window.speechSynthesis.speaking) {
        window.speechSynthesis.cancel();
        if (activeSpeakerBtn) {
            activeSpeakerBtn.classList.remove("speaking");
            activeSpeakerBtn.innerHTML = "🔊";
        }
        if (activeSpeakerBtn === buttonEl) {
            activeSpeakerBtn = null;
            return;
        }
    }
    
    // Clean text for natural reading (remove markdown and format markers)
    let cleanText = text.replace(/\*\*([^*]+)\*\*/g, "$1");
    cleanText = cleanText.replace(/\|/g, " ");
    cleanText = cleanText.replace(/:---/g, " ");
    cleanText = cleanText.replace(/\n/g, " ");
    
    const utterance = new SpeechSynthesisUtterance(cleanText);
    const transLang = langCode === "hinglish" ? "hi" : langCode;
    const locales = {
        en: "en-IN",
        hi: "hi-IN",
        mr: "mr-IN",
        gu: "gu-IN",
        pa: "pa-IN",
        bn: "bn-IN",
        ta: "ta-IN",
        te: "te-IN",
        kn: "kn-IN",
        ml: "ml-IN"
    };
    utterance.lang = locales[transLang] || "en-IN";
    
    buttonEl.classList.add("speaking");
    buttonEl.innerHTML = "🛑";
    activeSpeakerBtn = buttonEl;
    
    utterance.onend = () => {
        buttonEl.classList.remove("speaking");
        buttonEl.innerHTML = "🔊";
        if (activeSpeakerBtn === buttonEl) {
            activeSpeakerBtn = null;
        }
    };
    
    utterance.onerror = () => {
        buttonEl.classList.remove("speaking");
        buttonEl.innerHTML = "🔊";
        if (activeSpeakerBtn === buttonEl) {
            activeSpeakerBtn = null;
        }
    };
    
    window.speechSynthesis.speak(utterance);
}

// ==========================================================================
// Recommendation Engine Frontend Controller
// ==========================================================================

function setupRecommender() {
    const tabs = document.querySelectorAll(".tab-btn");
    const contents = document.querySelectorAll(".tab-content");
    
    // Tab switching
    tabs.forEach(tab => {
        tab.addEventListener("click", () => {
            tabs.forEach(t => t.classList.remove("active"));
            contents.forEach(c => c.classList.remove("active"));
            
            tab.classList.add("active");
            const target = tab.getAttribute("data-tab");
            document.getElementById(target).classList.add("active");
        });
    });
    
    // Presets configuration
    const presets = {
        ramesh: {
            state: "Bihar",
            crop: "Paddy",
            land: 1.2,
            income: 120000,
            gender: "Male",
            age: 42,
            farming: "Conventional",
            lang: "en"
        },
        sunita: {
            state: "Maharashtra",
            crop: "Cotton",
            land: 1.8,
            income: 180000,
            gender: "Female",
            age: 38,
            farming: "Organic",
            lang: "hi"
        },
        gurpreet: {
            state: "Punjab",
            crop: "Wheat",
            land: 3.5,
            income: 450000,
            gender: "Male",
            age: 50,
            farming: "Conventional",
            lang: "en"
        }
    };
    
    const presetCards = document.querySelectorAll(".preset-card");
    presetCards.forEach(card => {
        card.addEventListener("click", () => {
            const key = card.getAttribute("data-preset");
            const p = presets[key];
            if (p) {
                document.getElementById("farmerState").value = p.state;
                document.getElementById("cropType").value = p.crop;
                document.getElementById("landSize").value = p.land;
                document.getElementById("annualIncome").value = p.income;
                document.getElementById("farmerGender").value = p.gender;
                document.getElementById("farmerAge").value = p.age;
                document.getElementById("farmingType").value = p.farming;
                document.getElementById("preferLanguage").value = p.lang;
                
                // Submit form automatically
                document.getElementById("recommendForm").dispatchEvent(new Event("submit"));
            }
        });
    });
    
    // Form submission
    const form = document.getElementById("recommendForm");
    if (form) {
        form.addEventListener("submit", async (e) => {
            e.preventDefault();
            
            const submitBtn = document.getElementById("getRecBtn");
            submitBtn.disabled = true;
            submitBtn.textContent = "⌛ Fetching Recommendations...";
            
            const stateVal = document.getElementById("farmerState").value;
            const cropVal = document.getElementById("cropType").value.trim();
            const landVal = document.getElementById("landSize").value;
            const incomeVal = document.getElementById("annualIncome").value;
            const genderVal = document.getElementById("farmerGender").value;
            const ageVal = document.getElementById("farmerAge").value;
            const farmingVal = document.getElementById("farmingType").value;
            const langVal = document.getElementById("preferLanguage").value;
            const goalVal = document.getElementById("farmerGoal") ? document.getElementById("farmerGoal").value : "";
            const seasonVal = document.getElementById("farmingSeason") ? document.getElementById("farmingSeason").value : "";

            const payload = {
                state: stateVal || null,
                crop_type: cropVal || null,
                land_size: landVal ? parseFloat(landVal) : null,
                annual_income: incomeVal ? parseFloat(incomeVal) : null,
                gender: genderVal || null,
                age: ageVal ? parseInt(ageVal) : null,
                farming_type: farmingVal || null,
                language: langVal || "en",
                goal: goalVal || null,
                season: seasonVal || null
            };
            
            try {
                const res = await fetch("/api/recommendations", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    cache: "no-store",
                    body: JSON.stringify(payload)
                });
                
                const data = await res.json();
                if (data.recommendations) {
                    console.log("[Recommender] Successfully fetched recommendations:", data.recommendations);
                    renderRecommendationCards(data.recommendations);
                } else {
                    alert("Error: " + (data.error || "Failed to retrieve recommendations."));
                }
            } catch (err) {
                console.error("[Recommender] Error fetching recommendations:", err);
                alert("Error: Network connection failure.");
            } finally {
                submitBtn.disabled = false;
                submitBtn.textContent = "✨ Get Recommendations";
            }
        });
    }
}

function renderRecommendationCards(recommendations) {
    const grid = document.getElementById("recommendationsGrid");
    const countEl = document.getElementById("resultsCount");
    
    grid.innerHTML = "";
    
    if (recommendations.length === 0) {
        countEl.textContent = "0 Schemes Found";
        grid.innerHTML = `
            <div class="no-results">
                <div class="no-results-icon">🌾</div>
                <p>No agricultural schemes found in the knowledge base.</p>
            </div>
        `;
        return;
    }

    // Check if fallback
    const isFallback = recommendations[0].is_fallback;
    if (isFallback) {
        countEl.textContent = "General Suggestions";
        const alertDiv = document.createElement("div");
        alertDiv.className = "fallback-alert";
        alertDiv.innerHTML = `
            <div class="fallback-alert-content">
                ⚠️ <strong>General Suggestions:</strong> ${recommendations[0].reason || "No strong profile match found. Showing generic agriculture schemes."}
            </div>
        `;
        grid.appendChild(alertDiv);
    } else {
        countEl.textContent = `${recommendations.length} Schemes Found`;
    }
    
    recommendations.forEach(rec => {
        const card = document.createElement("div");
        card.className = "rec-card";
        if (isFallback) {
            card.classList.add("fallback-card");
        }
        
        // Determine compatibility badge class
        const compBadgeClass = rec.compatibility >= 80 ? "high" : (rec.compatibility >= 50 ? "medium" : "low");
        // Determine confidence badge class
        const confBadgeClass = rec.confidence ? rec.confidence.toLowerCase() : "medium";
        
        // Build Why list items
        const whyItemsHtml = rec.why_recommended && rec.why_recommended.length > 0
            ? rec.why_recommended.map(exp => `<div class="rec-why-item">${exp}</div>`).join("")
            : `<div class="rec-why-item">✓ General agricultural scheme relevance</div>`;
        
        const websiteLinkHtml = rec.url ? `
            <div class="rec-footer">
                <a href="${rec.url}" target="_blank" class="rec-btn-link">
                    🌐 View Website
                </a>
            </div>
        ` : "";
        
        card.innerHTML = `
            <div class="rec-header">
                <div class="rec-title-area">
                    <h3 class="rec-title">${rec.scheme_name}</h3>
                    <div class="rec-meta-row">
                        <span class="rec-state">State/Coverage: ${rec.state}</span>
                        <span class="rec-confidence-badge ${confBadgeClass}">Confidence: ${rec.confidence || "Medium"}</span>
                    </div>
                </div>
                <div class="rec-badge ${compBadgeClass}">${rec.compatibility}% Match</div>
            </div>
            <p class="rec-description">${rec.description}</p>
            <div class="rec-why">
                <h5>Why Recommended</h5>
                <div class="rec-why-list">
                    ${whyItemsHtml}
                </div>
            </div>
            ${websiteLinkHtml}
        `;
        grid.appendChild(card);
    });
}
