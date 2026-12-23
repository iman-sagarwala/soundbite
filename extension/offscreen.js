const audioQueue = [];
let playing = false;

chrome.runtime.onMessage.addListener((message) => {
  if (
    message?.target !== "soundbite-offscreen" ||
    message.type !== "play-audio" ||
    !message.dataUrl
  ) {
    return;
  }

  audioQueue.push(message.dataUrl);
  playNext();
});

async function playNext() {
  if (playing || !audioQueue.length) {
    return;
  }

  playing = true;

  const audio = new Audio(audioQueue.shift());

  audio.onended = () => {
    playing = false;
    playNext();
  };

  audio.onerror = () => {
    playing = false;
    playNext();
  };

  try {
    await audio.play();
  } catch (error) {
    console.error("Soundbite could not play generated audio:", error);
    playing = false;
    playNext();
  }
}
