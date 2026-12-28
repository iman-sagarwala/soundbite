const pending = new Map();
let lastSelectedText = '';

function rememberSelection(){
  const text=String(window.getSelection()?.toString()||'').trim();
  // Keep the last non-empty selection. Opening the extension popup can make
  // the browser's live selection temporarily disappear.
  if(text)lastSelectedText=text;
}

document.addEventListener('mouseup',rememberSelection,true);
document.addEventListener('keyup',rememberSelection,true);
document.addEventListener('selectionchange',rememberSelection,true);

function makeRequestId(){
  return 'sb_' + Date.now() + '_' + Math.random().toString(36).slice(2);
}

function askSoundbitePage(type, payload, sendResponse, timeoutMs=5000){
  const requestId=makeRequestId();
  const timer=setTimeout(()=>{
    pending.delete(requestId);
    sendResponse({ok:false,error:'Soundbite did not respond. Open the Soundbite tab first.'});
  },timeoutMs);
  pending.set(requestId,{timer,sendResponse});
  window.postMessage({source:'soundbite-extension',type,requestId,...payload},'*');
}

window.addEventListener('message',event=>{
  if(event.source!==window)return;
  const message=event.data;
  if(!message || message.source!=='soundbite-page')return;

  // Generated audio is forwarded to the extension's offscreen audio page.
  // That page can play it without relying on the webpage's autoplay state.
  if(message.type==='soundbite-audio-chunk'){
    chrome.runtime.sendMessage({
      type:'soundbite-audio-chunk',
      dataUrl:message.dataUrl||''
    }).catch(()=>{});
    return;
  }

  if(message.type==='soundbite-progress'){
    chrome.runtime.sendMessage({
      type:'soundbite-progress',
      requestId:message.requestId,
      done:message.done||0,
      total:message.total||0,
      phase:message.phase||'generating',
      error:message.error||''
    }).catch(()=>{});
    return;
  }

  const request=pending.get(message.requestId);
  if(!request)return;
  clearTimeout(request.timer);
  pending.delete(message.requestId);
  request.sendResponse(message);
});

chrome.runtime.onMessage.addListener((message,sender,sendResponse)=>{
  if(message.type==='soundbite-get-selection'){
    rememberSelection();
    sendResponse({
      ok:true,
      text:String(window.getSelection()?.toString()||'').trim()||lastSelectedText
    });
    return false;
  }

  if(message.type==='soundbite-get-voices'){
    askSoundbitePage('soundbite-get-voices',{},sendResponse);
    return true;
  }

  if(message.type==='soundbite-speak'){
    askSoundbitePage('soundbite-speak',{
      text:message.text||'',
      voiceId:message.voiceId||null
    },sendResponse);
    return true;
  }

  if(message.type==='soundbite-speak-pdf'){
    // PDF rendering/OCR can take longer than ordinary highlighted text.
    askSoundbitePage('soundbite-speak-pdf',{
      pdfBase64:message.pdfBase64||'',
      fileName:message.fileName||'document.pdf',
      voiceId:message.voiceId||null
    },sendResponse,180000);
    return true;
  }
});
