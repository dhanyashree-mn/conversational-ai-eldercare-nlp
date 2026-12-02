// Grab elements from the mobile page
const elBtn = document.getElementById("btnRecord");
const elFile = document.getElementById("filePick");
const elResult = document.getElementById("result");
const elDebug = document.getElementById("debug");
const elSpeak = document.getElementById("btnSpeak");
const elAlerts = document.getElementById("alerts");

// API endpoint (relative to Flask/ngrok)
const API_VOICE = "/api/voice";

// Recording state
let mediaRecorder = null;
let chunks = [];
let isRecording = false;

// Conversation / alerts state
let lastReply = "";
let recentAlerts = [];

// ---------- Utility logging ----------

function log(msg) {
  elDebug.textContent =
    (elDebug.textContent === "—" ? "" : elDebug.textContent + "\n") + msg;
}

// ---------- UI helpers ----------

function setRecordingUI(on) {
  isRecording = on;
  if (on) {
    elBtn.disabled = false;
    elBtn.querySelector("span:nth-child(2)").textContent = "Tap to stop";
  } else {
    elBtn.disabled = false;
    elBtn.querySelector("span:nth-child(2)").textContent = "Tap to start";
  }
}

// ---------- Posting audio to /api/voice ----------

async function postAudioBlob(blob, filename) {
  try {
    const formData = new FormData();
    // IMPORTANT: Flask expects field name "audio"
    formData.append("audio", blob, filename || "recording.webm");

    log("Uploading audio…");
    const res = await fetch(API_VOICE, {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      log("Server error: HTTP " + res.status);
      elResult.textContent = "Error: " + (res.statusText || res.status);
      return;
    }

    const data = await res.json();
    showResult(data);
  } catch (err) {
    log("Upload error: " + (err.message || err));
    elResult.textContent = "Error sending audio.";
  }
}

// ---------- Display + TTS ----------

function showResult(obj) {
  // Build a clean display instead of raw JSON
  let text = "";

  if (obj.transcript) {
    text += "You said: " + obj.transcript + "\n\n";
  }
  if (obj.reply) {
    text += "Assistant: " + obj.reply + "\n";
  }

  if (!text) {
    // Fallback if shape changes
    text = JSON.stringify(obj, null, 2);
  }

  elResult.textContent = text;

  // Store reply for manual "Play reply" button
  lastReply = obj.reply || "";
  elSpeak.disabled = !lastReply;

  // Try auto-speaking (works well on Android Chrome; iOS may block)
  if (obj.reply && "speechSynthesis" in window) {
    try {
      const u = new SpeechSynthesisUtterance(obj.reply);
      u.lang = "en-GB"; // adjust if you prefer en-US etc.
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(u);
    } catch (e) {
      log("speechSynthesis auto-play error: " + e.message);
    }
  } else if (!("speechSynthesis" in window)) {
    log("speechSynthesis not supported in this browser");
  }
}

// Manual "Play reply" (better for iOS)
elSpeak.addEventListener("click", () => {
  if (!lastReply) {
    log("No reply to speak yet");
    return;
  }
  if (!("speechSynthesis" in window)) {
    log("speechSynthesis not supported, cannot speak reply");
    return;
  }
  try {
    const u = new SpeechSynthesisUtterance(lastReply);
    u.lang = "en-GB";
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(u);
  } catch (e) {
    log("speechSynthesis manual error: " + e.message);
  }
});

// ---------- Recording (MediaRecorder) ----------

function startRecording() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    log("getUserMedia not supported in this browser");
    alert("Your browser does not support in-page recording. Please use the fallback button.");
    return;
  }

  navigator.mediaDevices
    .getUserMedia({ audio: true })
    .then((stream) => {
      chunks = [];
      mediaRecorder = new MediaRecorder(stream);

      mediaRecorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) {
          chunks.push(e.data);
        }
      };

      mediaRecorder.onstop = async () => {
        setRecordingUI(false);

        if (!chunks.length) {
          log("No audio captured.");
          stream.getTracks().forEach((t) => t.stop());
          return;
        }

        const blob = new Blob(chunks, { type: "audio/webm" });
        log("Upload ok");
        await postAudioBlob(blob, "recording.webm");
        chunks = [];
        stream.getTracks().forEach((t) => t.stop());
        mediaRecorder = null;
      };

      mediaRecorder.start();
      setRecordingUI(true);
      log("Recording started (" + (mediaRecorder.mimeType || "audio/webm") + ")");
    })
    .catch((err) => {
      log("Error accessing microphone: " + (err.message || err));
      alert("Could not access the microphone. Please check browser permissions.");
    });
}

function stopRecording() {
  if (mediaRecorder && isRecording) {
    mediaRecorder.stop();
  }
}

// Toggle handler for the mic button
function onRecordClick() {
  if (isRecording) {
    stopRecording();
  } else {
    startRecording();
  }
}

elBtn.addEventListener("click", onRecordClick);

// ---------- Fallback: file input (works on iOS Safari) ----------

elFile.addEventListener("change", async (ev) => {
  const files = ev.target.files;
  const f = files && files[0];
  if (!f) return;

  elResult.textContent = "—";
  log("Uploading picked file: " + f.name + " (" + (f.type || "unknown") + ")");
  await postAudioBlob(f, f.name || "audio.m4a");
  elFile.value = ""; // reset
});

// ---------- Reminder polling (/api/due) ----------

async function pollDueReminders() {
  try {
    const res = await fetch("/api/due?clear=1");
    if (!res.ok) {
      log("due poll HTTP " + res.status);
      return;
    }
    const data = await res.json();
    if (!data || !Array.isArray(data.due) || data.due.length === 0) {
      return; // nothing new
    }

    data.due.forEach(showReminderAlert);
  } catch (err) {
    log("due poll error: " + (err.message || err));
  }
}

function showReminderAlert(rem) {
  const title = rem.title || "Reminder";
  const msg = rem.message || "🔔 Reminder due: " + title;
  const when = rem.due_utc || "";

  const line = msg + (when ? " (" + when + " UTC)" : "");

  // Keep last few alerts
  recentAlerts.unshift(line);
  recentAlerts = recentAlerts.slice(0, 5);
  elAlerts.textContent = recentAlerts.join("\n");

  // Vibrate where supported (Android etc.)
  if ("vibrate" in navigator) {
    navigator.vibrate([120, 80, 120]);
  }

  // Optional: browser notification (if permission granted)
  if ("Notification" in window && Notification.permission === "granted") {
    try {
      new Notification(msg);
    } catch (e) {
      log("Notification error: " + e.message);
    }
  }
}

// ---------- Initialisation ----------

// Ask for notification permission and start polling reminders when page loads
window.addEventListener("load", () => {
  if ("Notification" in window && Notification.permission === "default") {
    Notification.requestPermission().catch(() => {});
  }

  // Start polling every 25 seconds
  pollDueReminders();
  setInterval(pollDueReminders, 25000);
});
