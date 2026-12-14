/* Primary-only Gemini Live WebSocket voice call client & reactive portrait controller. */
(function () {
  "use strict";

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatTimer(totalSec) {
    var sec = Math.max(0, Math.floor(totalSec));
    var m = Math.floor(sec / 60);
    var s = sec % 60;
    return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
  }

  function initLiveCall() {
    var startBtn = document.getElementById("start-live-call-btn");
    var callBar = document.getElementById("live-call-bar");
    if (!startBtn || !callBar) return;

    var appShell = document.getElementById("app-shell");
    var composerForm = document.getElementById("composer-form");
    var chatStream = document.getElementById("chat-stream");
    var portraitStage = document.getElementById("portrait-stage");
    var statePill = document.getElementById("live-call-state-pill");
    var timerEl = document.getElementById("live-call-timer");
    var usageEl = document.getElementById("live-call-usage");
    var recallBadge = document.getElementById("live-call-recall-badge");
    var micMeterFill = document.getElementById("live-mic-meter-fill");
    var captionEl = document.getElementById("live-call-caption");
    var muteBtn = document.getElementById("live-mute-btn");
    var pttBtn = document.getElementById("live-ptt-btn");
    var endBtn = document.getElementById("live-end-call-btn");
    var textForm = document.getElementById("live-text-form");
    var textInput = document.getElementById("live-text-input");

    var wsPath = startBtn.getAttribute("data-live-ws-path") || "";
    var portraitBase = startBtn.getAttribute("data-portrait-base-url") || "/static/portraits/";
    var portraitScale = startBtn.getAttribute("data-portrait-scale") || "1";
    var companionName = startBtn.getAttribute("data-companion-name") || "Companion";
    var speakerName = startBtn.getAttribute("data-speaker-name") || "You";
    var defaultSilenceGate = startBtn.getAttribute("data-silence-gate") !== "0";

    var active = false;
    var ws = null;
    var audioCtx = null;
    var micStream = null;
    var micSourceNode = null;
    var captureNode = null;
    var silentSinkNode = null;
    var playbackNode = null;
    var timerInterval = null;
    var drainTimeout = null;
    var callStartMs = 0;

    var muted = false;
    var pttEnabled = false;
    var pttHeld = false;
    var currentPortraitState = "neutral";
    var pendingEmotionAfterDrain = null;
    var playbackIsActive = false;

    function setStatePill(label, cls) {
      if (!statePill) return;
      statePill.textContent = label;
      statePill.className = "live-call-state-pill" + (cls ? " " + cls : "");
    }

    function renderStaticPortrait(stateName) {
      if (!portraitStage) return;
      var safeState = String(stateName || "neutral").toLowerCase().replace(/[^a-z0-9_-]/g, "") || "neutral";
      currentPortraitState = safeState;
      var src = portraitBase + safeState + ".png";
      var fallback = portraitBase + "neutral.png";
      portraitStage.innerHTML =
        '<div class="portrait-frame" style="--portrait-scale: ' + escapeHtml(portraitScale) + ';" data-portrait-state="' + escapeHtml(safeState) + '">' +
        '<img class="portrait-img" src="' + escapeHtml(src) + '" alt="' + escapeHtml(companionName + " — " + safeState) + '" width="256" height="256" onerror="this.onerror=null;this.src=\'' + escapeHtml(fallback) + '\'">' +
        "</div>" +
        '<div class="portrait-meta"><span class="portrait-name">' + escapeHtml(companionName) + '</span><span class="portrait-state-label">' + escapeHtml(safeState.replace(/_/g, " ")) + "</span></div>";
    }

    function renderTalkingPortrait(paused, speakingGlow) {
      if (!portraitStage) return;
      var frame = portraitStage.querySelector(".portrait-frame.is-talking");
      if (!frame) {
        var t1 = portraitBase + "talking_1.png";
        var t2 = portraitBase + "talking_2.png";
        var fallback = portraitBase + "neutral.png";
        portraitStage.innerHTML =
          '<div class="portrait-frame is-talking' + (paused ? " is-talking-paused" : "") + (speakingGlow ? " is-live-speaking" : "") + '" style="--portrait-scale: ' + escapeHtml(portraitScale) + ';" data-portrait-state="talking">' +
          '<img class="portrait-img portrait-talk-frame portrait-talk-frame-1" src="' + escapeHtml(t1) + '" alt="' + escapeHtml(companionName + " — talking") + '" width="256" height="256" onerror="this.onerror=null;this.src=\'' + escapeHtml(fallback) + '\'">' +
          '<img class="portrait-img portrait-talk-frame portrait-talk-frame-2" src="' + escapeHtml(t2) + '" alt="" aria-hidden="true" width="256" height="256" onerror="this.onerror=null;this.src=\'' + escapeHtml(fallback) + '\'">' +
          "</div>" +
          '<div class="portrait-meta"><span class="portrait-name">' + escapeHtml(companionName) + '</span><span class="portrait-state-label">talking</span></div>';
        currentPortraitState = "talking";
        return;
      }
      frame.classList.toggle("is-talking-paused", Boolean(paused));
      frame.classList.toggle("is-live-speaking", Boolean(speakingGlow));
    }

    function syncCaptureConfig() {
      if (!captureNode) return;
      captureNode.port.postMessage({
        type: "config",
        muted: muted,
        silenceGate: defaultSilenceGate,
        pttEnabled: pttEnabled,
        pttActive: pttHeld,
      });
    }

    function appendFinalizedTurn(msg) {
      if (!chatStream) return;
      var emptyPlaceholder = document.getElementById("chat-empty-placeholder");
      if (emptyPlaceholder) emptyPlaceholder.remove();

      if (msg.user_text) {
        var modBadge =
          msg.input_modality === "typed_in_call"
            ? '<span class="live-badge is-typed" title="Typed verbatim into the call text box">typed in call</span>'
            : '<span class="live-badge is-voice" title="Live speech transcription">voice</span>';
        var uArt = document.createElement("article");
        uArt.className = "msg msg-user";
        if (msg.user_turn_id) uArt.id = "turn-" + msg.user_turn_id;
        uArt.innerHTML =
          '<header class="msg-header"><span class="msg-author">' +
          escapeHtml(speakerName) + " " + modBadge +
          '</span><span class="msg-meta">live</span></header>' +
          '<div class="msg-body">' + escapeHtml(msg.user_text).replace(/\n/g, "<br>") + "</div>";
        chatStream.appendChild(uArt);
      }

      if (msg.assistant_text || (msg.tool_calls && msg.tool_calls.length)) {
        var emo = msg.emotion || "neutral";
        var emoLabel = msg.emotion_source === "live_inferred" ? emo + " (inferred)" : emo;
        var badges = '<span class="live-badge is-voice">live</span>';
        if (msg.interrupted) {
          badges += ' <span class="live-badge is-interrupted">interrupted</span>';
        }
        var toolsHtml = "";
        if (Array.isArray(msg.tool_calls) && msg.tool_calls.length > 0) {
          var items = msg.tool_calls
            .map(function (tc) {
              var st = tc.status || "completed";
              var ex = tc.result_excerpt ? " — " + escapeHtml(tc.result_excerpt) : "";
              return "<div><code>" + escapeHtml(tc.name) + "</code> [" + escapeHtml(st) + "]" + ex + "</div>";
            })
            .join("");
          toolsHtml =
            '<details class="shadow-details"><summary>Tools (' +
            msg.tool_calls.length +
            ')</summary><div class="shadow-details-body">' +
            items +
            "</div></details>";
        }
        var miniSrc = portraitBase + emo + ".png";
        var miniFb = portraitBase + "neutral.png";
        var aArt = document.createElement("article");
        aArt.className = "msg msg-assistant";
        if (msg.assistant_turn_id) aArt.id = "turn-" + msg.assistant_turn_id;
        aArt.innerHTML =
          '<header class="msg-header msg-header-with-portrait">' +
          '<div class="msg-mini-portrait"><img class="mini-portrait-img" src="' + escapeHtml(miniSrc) + '" alt="" onerror="this.onerror=null;this.src=\'' + escapeHtml(miniFb) + '\'"></div>' +
          '<div class="msg-header-info">' +
          '<span class="msg-author">' + escapeHtml(companionName) + " " + badges + "</span>" +
          '<span class="msg-meta">live | ' + escapeHtml(emoLabel) + "</span>" +
          "</div></header>" +
          toolsHtml +
          '<div class="msg-body">' + escapeHtml(msg.assistant_text || "(interrupted)").replace(/\n/g, "<br>") + "</div>";
        chatStream.appendChild(aArt);
      }
      chatStream.scrollTop = chatStream.scrollHeight;
    }

    function teardownCall(sendHangup) {
      if (!active) return;
      active = false;
      if (timerInterval) {
        clearInterval(timerInterval);
        timerInterval = null;
      }
      if (drainTimeout) {
        clearTimeout(drainTimeout);
        drainTimeout = null;
      }
      if (sendHangup && ws && ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(JSON.stringify({ type: "hang_up" }));
        } catch (_e) {}
      }
      if (ws) {
        try { ws.close(); } catch (_e) {}
        ws = null;
      }
      if (captureNode) {
        try { captureNode.disconnect(); } catch (_e) {}
        captureNode = null;
      }
      if (micSourceNode) {
        try { micSourceNode.disconnect(); } catch (_e) {}
        micSourceNode = null;
      }
      if (silentSinkNode) {
        try { silentSinkNode.disconnect(); } catch (_e) {}
        silentSinkNode = null;
      }
      if (playbackNode) {
        try { playbackNode.disconnect(); } catch (_e) {}
        playbackNode = null;
      }
      if (micStream) {
        micStream.getTracks().forEach(function (t) { t.stop(); });
        micStream = null;
      }
      if (audioCtx) {
        try { audioCtx.close(); } catch (_e) {}
        audioCtx = null;
      }
      if (appShell) appShell.classList.remove("is-live-call");
      callBar.hidden = true;
      if (composerForm) composerForm.hidden = false;
      if (captionEl) {
        captionEl.hidden = true;
        captionEl.textContent = "";
      }
      if (pendingEmotionAfterDrain) {
        renderStaticPortrait(pendingEmotionAfterDrain);
        pendingEmotionAfterDrain = null;
      } else if (currentPortraitState === "talking" || currentPortraitState === "thinking") {
        renderStaticPortrait("neutral");
      }
    }

    async function startCall() {
      if (active || !wsPath) return;
      active = true;
      muted = false;
      pttEnabled = false;
      pttHeld = false;
      pendingEmotionAfterDrain = null;
      playbackIsActive = false;

      if (appShell) appShell.classList.add("is-live-call");
      if (composerForm) composerForm.hidden = true;
      callBar.hidden = false;
      muteBtn.textContent = "Mute";
      muteBtn.setAttribute("aria-pressed", "false");
      pttBtn.textContent = "PTT: Off";
      pttBtn.setAttribute("aria-pressed", "false");
      if (usageEl) usageEl.textContent = "";
      if (recallBadge) recallBadge.hidden = true;
      setStatePill("Connecting…", "is-connecting");

      callStartMs = Date.now();
      if (timerEl) timerEl.textContent = "00:00";
      timerInterval = setInterval(function () {
        if (timerEl) timerEl.textContent = formatTimer((Date.now() - callStartMs) / 1000);
      }, 1000);

      try {
        micStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
            channelCount: 1,
          },
        });
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        if (audioCtx.state === "suspended") {
          await audioCtx.resume();
        }
        await audioCtx.audioWorklet.addModule("/static/js/live_audio_worklet.js?v=2");

        micSourceNode = audioCtx.createMediaStreamSource(micStream);
        captureNode = new AudioWorkletNode(audioCtx, "live-capture-processor", {
          processorOptions: { silenceGate: defaultSilenceGate },
        });
        // Route captureNode through a zero-gain sink into destination so Chromium's
        // audio graph actively pulls LiveCaptureProcessor.process() without echo.
        silentSinkNode = audioCtx.createGain();
        silentSinkNode.gain.value = 0;
        micSourceNode.connect(captureNode);
        captureNode.connect(silentSinkNode);
        silentSinkNode.connect(audioCtx.destination);

        playbackNode = new AudioWorkletNode(audioCtx, "live-playback-processor");
        playbackNode.connect(audioCtx.destination);

        captureNode.port.onmessage = function (ev) {
          var m = ev.data || {};
          if (m.type === "mic_rms" && micMeterFill) {
            var pct = Math.min(100, Math.round(m.rms * 420));
            micMeterFill.style.width = pct + "%";
          } else if (m.type === "pcm" && ws && ws.readyState === WebSocket.OPEN) {
            ws.send(m.buffer);
          } else if (m.type === "audio_stream_end" && ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "audio_stream_end" }));
          }
        };

        playbackNode.port.onmessage = function (ev) {
          var m = ev.data || {};
          if (m.type === "playback_rms") {
            playbackIsActive = Boolean(m.playing);
            if (playbackIsActive) {
              if (drainTimeout) {
                clearTimeout(drainTimeout);
                drainTimeout = null;
              }
              renderTalkingPortrait(false, true);
            }
          } else if (m.type === "playback_drained") {
            playbackIsActive = false;
            if (drainTimeout) clearTimeout(drainTimeout);
            drainTimeout = setTimeout(function () {
              drainTimeout = null;
              if (playbackIsActive) return;
              if (pendingEmotionAfterDrain) {
                renderStaticPortrait(pendingEmotionAfterDrain);
                pendingEmotionAfterDrain = null;
              } else if (currentPortraitState === "talking") {
                renderTalkingPortrait(true, false);
              }
            }, 180);
          }
        };

        var proto = window.location.protocol === "https:" ? "wss:" : "ws:";
        ws = new WebSocket(proto + "//" + window.location.host + wsPath);
        ws.binaryType = "arraybuffer";

        ws.onmessage = function (ev) {
          if (ev.data instanceof ArrayBuffer) {
            if (playbackNode) {
              playbackNode.port.postMessage({ type: "pcm", buffer: ev.data }, [ev.data]);
            }
            return;
          }
          var msg = null;
          try { msg = JSON.parse(ev.data); } catch (_e) { return; }
          if (!msg || typeof msg !== "object") return;

          if (msg.type === "status") {
            var st = msg.state || "";
            if (st === "listening") setStatePill("Listening", "is-listening");
            else if (st === "speaking") setStatePill("Speaking", "is-speaking");
            else if (st === "reconnecting") setStatePill("Reconnecting…", "is-connecting");
            else if (st === "ended") setStatePill(msg.detail || "Call ended", "");
          } else if (msg.type === "tool_start") {
            var tnames = (msg.tools || []).join(", ");
            setStatePill("Tool: " + tnames, "is-thinking");
            renderStaticPortrait("thinking");
          } else if (msg.type === "tool_done") {
            setStatePill("Listening", "is-listening");
          } else if (msg.type === "audio_clear") {
            if (playbackNode) playbackNode.port.postMessage({ type: "clear" });
            renderTalkingPortrait(true, false);
          } else if (msg.type === "transcript_delta" && captionEl) {
            var who = msg.role === "user" ? speakerName : companionName;
            captionEl.hidden = false;
            captionEl.textContent = who + ": " + (msg.text || "");
          } else if (msg.type === "emotion_declared") {
            pendingEmotionAfterDrain = msg.emotion || "neutral";
            if (!playbackIsActive) {
              renderStaticPortrait(pendingEmotionAfterDrain);
              pendingEmotionAfterDrain = null;
            }
          } else if (msg.type === "turn_finalized") {
            if (captionEl) {
              captionEl.hidden = true;
              captionEl.textContent = "";
            }
            appendFinalizedTurn(msg);
            if (msg.assistant_text || msg.interrupted) {
              pendingEmotionAfterDrain = msg.emotion || "neutral";
              if (!playbackIsActive) {
                renderStaticPortrait(pendingEmotionAfterDrain);
                pendingEmotionAfterDrain = null;
              }
            }
          } else if (msg.type === "usage_update" && usageEl) {
            var cu = msg.call_usage || {};
            var totTok = (cu.prompt_tokens || 0) + (cu.completion_tokens || 0);
            var usdStr =
              typeof msg.estimated_usd === "number"
                ? " · $" + msg.estimated_usd.toFixed(4)
                : "";
            var brlStr =
              typeof msg.estimated_brl === "number"
                ? " (R$ " + msg.estimated_brl.toFixed(2) + ")"
                : "";
            usageEl.textContent = totTok.toLocaleString() + " tok" + usdStr + brlStr;
            if (typeof msg.brl_per_usd === "number") {
              usageEl.title =
                "Live session tokens & estimated spend (1 USD = R$ " +
                msg.brl_per_usd.toFixed(2) +
                " from config/model_rates.json)";
            }
          } else if (msg.type === "ambient_recall" && recallBadge) {
            recallBadge.hidden = false;
            setTimeout(function () {
              if (recallBadge) recallBadge.hidden = true;
            }, 4000);
          } else if (msg.type === "error") {
            setStatePill(msg.detail || "Live error", "is-error");
          } else if (msg.type === "call_ended") {
            teardownCall(false);
          }
        };

        ws.onclose = function () {
          teardownCall(false);
        };
      } catch (err) {
        setStatePill("Mic/WS error: " + (err && err.message ? err.message : err), "is-error");
        setTimeout(function () { teardownCall(false); }, 2500);
      }
    }

    startBtn.addEventListener("click", function () {
      startCall();
    });

    if (muteBtn) {
      muteBtn.addEventListener("click", function () {
        muted = !muted;
        muteBtn.textContent = muted ? "Unmute" : "Mute";
        muteBtn.setAttribute("aria-pressed", muted ? "true" : "false");
        syncCaptureConfig();
      });
    }

    if (pttBtn) {
      pttBtn.addEventListener("click", function () {
        pttEnabled = !pttEnabled;
        pttHeld = false;
        pttBtn.textContent = pttEnabled ? "PTT: Hold Space" : "PTT: Off";
        pttBtn.setAttribute("aria-pressed", pttEnabled ? "true" : "false");
        syncCaptureConfig();
      });
    }

    document.addEventListener("keydown", function (ev) {
      if (!active || !pttEnabled || ev.code !== "Space") return;
      if (document.activeElement === textInput) return;
      ev.preventDefault();
      if (!pttHeld) {
        pttHeld = true;
        syncCaptureConfig();
        setStatePill("PTT Speaking", "is-listening");
      }
    });

    document.addEventListener("keyup", function (ev) {
      if (!active || !pttEnabled || ev.code !== "Space") return;
      if (document.activeElement === textInput) return;
      ev.preventDefault();
      if (pttHeld) {
        pttHeld = false;
        syncCaptureConfig();
        setStatePill("Listening", "is-listening");
      }
    });

    if (endBtn) {
      endBtn.addEventListener("click", function () {
        teardownCall(true);
      });
    }

    if (textForm && textInput) {
      textForm.addEventListener("submit", function (ev) {
        ev.preventDefault();
        var val = (textInput.value || "").trim();
        if (!val || !ws || ws.readyState !== WebSocket.OPEN) return;
        ws.send(JSON.stringify({ type: "text_input", text: val }));
        textInput.value = "";
      });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initLiveCall);
  } else {
    initLiveCall();
  }
})();
