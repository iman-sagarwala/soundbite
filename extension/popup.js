const urlInput=document.getElementById('soundbite-url');
const saveButton=document.getElementById('save-url');
const refreshButton=document.getElementById('refresh');
const voicesEl=document.getElementById('voices');
const statusEl=document.getElementById('status');
const progressWrap=document.getElementById('progress-wrap');
const progressFill=document.getElementById('progress-fill');
const progressLabel=document.getElementById('progress-label');
const progressPct=document.getElementById('progress-pct');

let progressRequestId=null;
let progressValue=0;
let progressTarget=0;
let progressAnimationFrame=0;

function setStatus(text,isError=false){
  statusEl.textContent=text;
  statusEl.style.color=isError?'#ff8d8d':'#9ca3af';
}

function paintProgress(){
  progressFill.style.width=Math.max(0,Math.min(100,progressValue))+'%';
  progressPct.textContent=Math.round(progressValue)+'%';
}

function animateProgress(){
  if(progressAnimationFrame)return;
  const tick=()=>{
    const distance=progressTarget-progressValue;
    if(Math.abs(distance)<0.08){
      progressValue=progressTarget;
      paintProgress();
      progressAnimationFrame=0;
      return;
    }
    // Move quickly at first, then ease toward the next confirmed checkpoint.
    // This fills the waiting time without ever reaching the next checkpoint
    // before Soundbite reports that the chunk actually finished.
    progressValue+=Math.sign(distance)*Math.max(0.04,Math.min(1.25,Math.abs(distance)*0.08));
    paintProgress();
    progressAnimationFrame=requestAnimationFrame(tick);
  };
  progressAnimationFrame=requestAnimationFrame(tick);
}

function showProgress(progress){
  if(!progress || !progress.total)return;
  const total=Number(progress.total)||1;
  const done=Math.min(total,Math.max(0,Number(progress.done)||0));
  const phase=progress.phase||'generating';

  // A new request should start its own bar instead of inheriting the previous
  // request's displayed percentage.
  if(progress.requestId && progress.requestId!==progressRequestId){
    progressRequestId=progress.requestId;
    progressValue=0;
    progressTarget=0;
  }

  const confirmedPct=done/total*100;
  progressValue=Math.max(progressValue,confirmedPct);
  progressWrap.style.display='block';

  if(phase==='error'){
    progressTarget=confirmedPct;
    progressLabel.textContent='generation failed';
    progressFill.style.background='#ff6b6b';
    setStatus(progress.error||'Soundbite could not generate the audio.',true);
  }else if(phase==='preparing'){
    progressTarget=0;
    progressLabel.textContent='preparing text…';
    progressFill.style.background='linear-gradient(90deg,#4d96ff,#c77dff)';
  }else if(phase==='extracting'){
    progressTarget=confirmedPct;
    progressLabel.textContent='extracting PDF · '+done+' of '+total+' pages';
    progressFill.style.background='linear-gradient(90deg,#c77dff,#4d96ff)';
  }else if(phase==='ready'){
    progressTarget=100;
    progressLabel.textContent='audio ready';
    progressFill.style.background='linear-gradient(90deg,#6bcb77,#4d96ff)';
  }else{
    // Ease toward just below the next real checkpoint. The next completed
    // chunk will snap the bar to its exact percentage and begin the next ease.
    const nextCheckpoint=done<total ? ((done+1)/total*100)-1 : 100;
    progressTarget=Math.max(confirmedPct,Math.min(95,nextCheckpoint));
    progressLabel.textContent='generating audio · '+done+' of '+total+' chunks';
    progressFill.style.background='linear-gradient(90deg,#4d96ff,#c77dff,#ff6b6b)';
  }
  paintProgress();
  animateProgress();
}

chrome.runtime.onMessage.addListener(message=>{
  if(message?.type==='soundbite-progress')showProgress(message);
});

async function restoreProgress(){
  try{
    const storage=chrome.storage.session||chrome.storage.local;
    const result=await storage.get({soundbiteProgress:null});
    const progress=result.soundbiteProgress;
    if(progress && Date.now()-(progress.updatedAt||0)<10*60*1000)showProgress(progress);
  }catch(e){}
}

function normalizedBase(value){
  return String(value||'').trim().replace(/\/$/,'');
}

async function getSettings(){
  const result=await chrome.storage.local.get({soundbiteUrl:''});
  urlInput.value=result.soundbiteUrl||'';
  return normalizedBase(result.soundbiteUrl);
}

async function findSoundbiteTab(){
  const base=normalizedBase((await chrome.storage.local.get({soundbiteUrl:''})).soundbiteUrl);
  if(!base)throw new Error('Enter your Soundbite Space URL first.');
  const tabs=await chrome.tabs.query({});
  const tab=tabs.find(item=>typeof item.url==='string' && item.url.startsWith(base));
  if(!tab || !tab.id)throw new Error('Open your Soundbite tab first.');
  return tab;
}

async function findActiveSourceTab(){
  const tabs=await chrome.tabs.query({active:true,currentWindow:true});
  const tab=tabs[0];
  if(!tab || !tab.id)throw new Error('Keep the webpage with highlighted text open.');
  return tab;
}

function isPdfTab(tab){
  return /\.pdf(?:$|[?#])/i.test(String(tab?.url||''));
}

function blobToBase64(blob){
  return new Promise((resolve,reject)=>{
    const reader=new FileReader();
    reader.onload=()=>resolve(String(reader.result||'').split(',')[1]||'');
    reader.onerror=()=>reject(new Error('Could not read the PDF from this tab.'));
    reader.readAsDataURL(blob);
  });
}

async function readPdf(tab,voiceId,sourceTab){
  const url=String(sourceTab?.url||'').split('#')[0];
  if(!/^(https?:\/\/|file:\/\/)/i.test(url))throw new Error('Open a direct PDF file in this tab first.');
  setStatus('downloading PDF for Soundbite…');
  const response=await fetch(url,{credentials:'include'});
  if(!response.ok)throw new Error('Could not download this PDF ('+response.status+').');
  const blob=await response.blob();
  const contentType=String(response.headers.get('content-type')||'').toLowerCase();
  if(!contentType.includes('pdf') && !/\.pdf(?:$|[?#])/i.test(url)){
    throw new Error('This tab is not serving a PDF file.');
  }
  if(blob.size>30*1024*1024)throw new Error('This PDF is over 30 MB; use a smaller file.');
  const pdfBase64=await blobToBase64(blob);
  await sendToTab(tab,{
    type:'soundbite-speak-pdf',
    pdfBase64,
    fileName:(url.split('/').pop()||'document.pdf').split('?')[0],
    voiceId
  },180000);
  setStatus('Reading PDF with Soundbite…');
}

async function checkSelection(){
  try{
    const sourceTab=await findActiveSourceTab();
    const selection=await sendToTab(sourceTab,{type:'soundbite-get-selection'});
    if(selection.text){
      setStatus('✓ text captured ('+selection.text.length+' characters). Choose a voice.');
    }else{
      setStatus('⚠ no text detected — highlight text on the webpage first.',true);
    }
  }catch(error){
    setStatus('⚠ highlight text on the webpage first.',true);
  }
}

function sendToTabOnce(tab,message,timeoutMs=5000){
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>reject(new Error('Soundbite did not respond. Open the Soundbite tab first.')),timeoutMs);
    chrome.tabs.sendMessage(tab.id,message,response=>{
      const error=chrome.runtime.lastError;
      clearTimeout(timer);
      if(error){reject(new Error(error.message));return;}
      if(!response?.ok){reject(new Error(response?.error||'Soundbite did not respond.'));return;}
      resolve(response);
    });
  });
}

async function sendToTab(tab,message,timeoutMs=5000){
  try{
    return await sendToTabOnce(tab,message,timeoutMs);
  }catch(error){
    if(!String(error.message).includes('Receiving end does not exist'))throw error;

    // Tabs that were already open when the extension was reloaded may not
    // have content.js yet. Inject it once, then retry the original request.
    await chrome.scripting.executeScript({
      target:{tabId:tab.id},
      files:['content.js']
    });
    return sendToTabOnce(tab,message,timeoutMs);
  }
}

async function loadVoices(){
  voicesEl.innerHTML='<div class="empty">loading voices…</div>';
  try{
    const tab=await findSoundbiteTab();
    const response=await sendToTab(tab,{type:'soundbite-get-voices'});
    renderVoices(tab,response.voices||[]);
    setStatus('connected to Soundbite.');
  }catch(error){
    voicesEl.innerHTML='<div class="empty">no voices loaded</div>';
    setStatus(error.message,true);
  }
}

function renderVoices(tab,voices){
  if(!voices.length){
    voicesEl.innerHTML='<div class="empty">No saved voices found.</div>';
    return;
  }
  voicesEl.innerHTML='';
  voices.forEach(voice=>{
    const button=document.createElement('button');
    button.className='voice';
    button.innerHTML='<span>'+escapeHtml(voice.name)+'</span><span class="voice-meta">'+(voice.active?'active':'read')+'</span>';
    button.addEventListener('click',()=>readSelection(tab,voice.voiceId));
    voicesEl.appendChild(button);
  });
}

async function readSelection(tab,voiceId){
  try{
    // The highlighted text belongs to the webpage the user was reading,
    // not to the Soundbite tab. The popup is opened over that source page.
    const sourceTab=await findActiveSourceTab();
    if(isPdfTab(sourceTab)){
      await readPdf(tab,voiceId,sourceTab);
      return;
    }
    const selection=await sendToTab(sourceTab,{type:'soundbite-get-selection'});
    if(!selection.text){
      setStatus('⚠ no text captured — highlight text, release the mouse, then try again.',true);
      return;
    }
    await sendToTab(tab,{type:'soundbite-speak',text:selection.text,voiceId});
    setStatus('Reading with Soundbite…');
  }catch(error){
    setStatus(error.message,true);
  }
}

function escapeHtml(value){
  return String(value).replace(/[&<>'"]/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[ch]));
}

saveButton.addEventListener('click',async()=>{
  const value=normalizedBase(urlInput.value);
  if(!/^https?:\/\//i.test(value)){setStatus('Enter a valid Soundbite URL.',true);return;}
  await chrome.storage.local.set({soundbiteUrl:value});
  setStatus('URL saved. Open that Soundbite tab, then refresh voices.');
});
refreshButton.addEventListener('click',loadVoices);
restoreProgress();
getSettings().then(async()=>{
  try{
    const sourceTab=await findActiveSourceTab();
    if(isPdfTab(sourceTab))setStatus('PDF detected — choose a voice to read it.');
    else await checkSelection();
  }catch(e){setStatus('Open a webpage or PDF, then try again.',true);}
});
