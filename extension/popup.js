const urlInput = document.getElementById("soundbite-url");
const saveButton = document.getElementById("save-url");
const refreshButton = document.getElementById("refresh");
const voicesEl = document.getElementById("voices");
const statusEl = document.getElementById("status");

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.style.color = isError ? "#ff8d8d" : "#9ca3af";
}

function normalizedBase(value) {
  return String(value || "").trim().replace(/\/$/, "");
}

async function getSettings() {
  const result = await chrome.storage.local.get({ soundbiteUrl: "" });
  urlInput.value = result.soundbiteUrl || "";
  return normalizedBase(result.soundbiteUrl);
}

async function findSoundbiteTab() {
  const base = normalizedBase(
    (await chrome.storage.local.get({ soundbiteUrl: "" })).soundbiteUrl
  );

  if (!base) {
    throw new Error("Enter your Soundbite Space URL first.");
  }

  const tabs = await chrome.tabs.query({});
  const tab = tabs.find(
    (item) => typeof item.url === "string" && item.url.startsWith(base)
  );

  if (!tab || !tab.id) {
    throw new Error("Open your Soundbite tab first.");
  }

  return tab;
}

async function findActiveSourceTab() {
  const tabs = await chrome.tabs.query({
    active: true,
    currentWindow: true
  });

  const tab = tabs[0];

  if (!tab || !tab.id) {
    throw new Error("Keep the webpage with highlighted text open.");
  }

  return tab;
}

function sendToTab(tab, message) {
  return new Promise((resolve, reject) => {
    chrome.tabs.sendMessage(tab.id, message, (response) => {
      const error = chrome.runtime.lastError;

      if (error) {
        reject(new Error(error.message));
        return;
      }

      if (!response?.ok) {
        reject(new Error(response?.error || "Soundbite did not respond."));
        return;
      }

      resolve(response);
    });
  });
}

async function loadVoices() {
  voicesEl.innerHTML = '<div class="empty">loading voices…</div>';

  try {
    const soundbiteTab = await findSoundbiteTab();
    const response = await sendToTab(soundbiteTab, {
      type: "soundbite-get-voices"
    });

    renderVoices(soundbiteTab, response.voices || []);
    setStatus("connected to Soundbite.");
  } catch (error) {
    voicesEl.innerHTML = '<div class="empty">no voices loaded</div>';
    setStatus(error.message, true);
  }
}

function renderVoices(soundbiteTab, voices) {
  if (!voices.length) {
    voicesEl.innerHTML = '<div class="empty">No saved voices found.</div>';
    return;
  }

  voicesEl.innerHTML = "";

  voices.forEach((voice) => {
    const button = document.createElement("button");
    button.className = "voice";

    button.innerHTML =
      "<span>" +
      escapeHtml(voice.name) +
      "</span><span class=\"voice-meta\">" +
      (voice.active ? "active" : "read") +
      "</span>";

    button.addEventListener("click", () => {
      readSelection(soundbiteTab, voice.voiceId);
    });

    voicesEl.appendChild(button);
  });
}

async function readSelection(soundbiteTab, voiceId) {
  try {
    const sourceTab = await findActiveSourceTab();

    const selection = await sendToTab(sourceTab, {
      type: "soundbite-get-selection"
    });

    if (!selection.text) {
      setStatus("Highlight text on a webpage first.", true);
      return;
    }

    await sendToTab(soundbiteTab, {
      type: "soundbite-speak",
      text: selection.text,
      voiceId
    });

    await chrome.tabs.update(soundbiteTab.id, { active: true });
    window.close();
  } catch (error) {
    setStatus(error.message, true);
  }
}

function escapeHtml(value) {
  return String(value).replace(/[&<>'"]/g, (character) => {
    return {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      "'": "&#39;",
      '"': "&quot;"
    }[character];
  });
}

saveButton.addEventListener("click", async () => {
  const value = normalizedBase(urlInput.value);

  if (!/^https?:\/\//i.test(value)) {
    setStatus("Enter a valid Soundbite URL.", true);
    return;
  }

  await chrome.storage.local.set({ soundbiteUrl: value });
  setStatus("URL saved. Open that Soundbite tab, then refresh voices.");
});

refreshButton.addEventListener("click", loadVoices);
getSettings();
