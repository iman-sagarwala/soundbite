const pending = new Map();

function makeRequestId() {
  return "sb_" + Date.now() + "_" + Math.random().toString(36).slice(2);
}

function askSoundbitePage(type, payload, sendResponse) {
  const requestId = makeRequestId();

  const timer = setTimeout(() => {
    pending.delete(requestId);
    sendResponse({
      ok: false,
      error: "Soundbite did not respond. Open the Soundbite tab first."
    });
  }, 5000);

  pending.set(requestId, { timer, sendResponse });

  window.postMessage(
    {
      source: "soundbite-extension",
      type,
      requestId,
      ...payload
    },
    "*"
  );
}

window.addEventListener("message", (event) => {
  if (event.source !== window) return;

  const message = event.data;
  if (!message || message.source !== "soundbite-page") return;

  if (message.type === "soundbite-audio-chunk") {
    chrome.runtime
      .sendMessage({
        type: "soundbite-audio-chunk",
        dataUrl: message.dataUrl || ""
      })
      .catch(() => {});

    return;
  }

  const request = pending.get(message.requestId);
  if (!request) return;

  clearTimeout(request.timer);
  pending.delete(message.requestId);
  request.sendResponse(message);
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === "soundbite-get-selection") {
    sendResponse({
      ok: true,
      text: String(window.getSelection()?.toString() || "").trim()
    });
    return false;
  }

  if (message.type === "soundbite-get-voices") {
    askSoundbitePage("soundbite-get-voices", {}, sendResponse);
    return true;
  }

  if (message.type === "soundbite-speak") {
    askSoundbitePage(
      "soundbite-speak",
      {
        text: message.text || "",
        voiceId: message.voiceId || null
      },
      sendResponse
    );

    return true;
  }
});
