"use strict";
const $ = (selector, base = document) => base.querySelector(selector);
const all = (selector, base = document) => [...base.querySelectorAll(selector)];
const dialog = $("#viewer");
const media = $("#media");
const clips = all(".screen video");
const playback = $("#playback");
let autoplay = !matchMedia("(prefers-reduced-motion: reduce)").matches;
const visible = new Set();

const copyCitation = $("#copy-citation");
if (copyCitation) {
  const code = $("#bibtex");
  const label = $("span", copyCitation);
  let resetLabel;
  copyCitation.hidden = false;
  copyCitation.addEventListener("click", async () => {
    clearTimeout(resetLabel);
    try {
      await navigator.clipboard.writeText(code.textContent);
      label.textContent = "Copied!";
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(code);
      label.textContent = "Text selected";
    }
    resetLabel = setTimeout(() => { label.textContent = "Copy BibTeX"; }, 2200);
  });
}

function updateButton() {
  const active = autoplay && clips.some(v => !v.paused);
  $("span",playback).textContent = active ? "Pause clips" : "Play clips";
  $("use",playback).setAttribute("href",active ? "#pause" : "#play");
}
function updateClips() {
  for (const video of clips) {
    if (autoplay && !document.hidden && !dialog.open && visible.has(video)) {
      video.muted = true;
      if (video.paused) video.play().catch(updateButton);
    } else video.pause();
  }
  updateButton();
}
const watch = new IntersectionObserver(entries => {
  for (const e of entries) {
    if (e.intersectionRatio > 0.20) visible.add(e.target);
    else visible.delete(e.target);
  }
  updateClips();
}, {threshold:[0,0.20,0.25]});
for (const v of clips) {
  watch.observe(v);
  v.addEventListener("play",updateButton);
  v.addEventListener("pause",updateButton);
}
document.addEventListener("visibilitychange",updateClips);
playback.addEventListener("click", () => {
  autoplay = !clips.some(v => !v.paused);
  updateClips();
});

function showViewer(title,node) {
  $("#viewer-title").textContent = title;
  media.replaceChildren(node);
  dialog.showModal();
  dialog.dispatchEvent(new Event("opened"));
  updateClips();
  $("#close").focus({preventScroll:true});
}
function playVideo(title,src,time=0,episode=false) {
  const player = document.createElement("video");
  player.controls = true;
  player.playsInline = true;
  if (episode) {
    player.loop = true;
    player.muted = true;
    player.setAttribute("controlslist","noplaybackrate");
  }
  player.src = src;
  player.addEventListener("loadedmetadata", () => {
    if (time && time < player.duration) player.currentTime = time;
  }, {once:true});
  showViewer(title,player);
  player.play().catch(() => {});
}
for (const clip of clips) {
  clip.parentElement.addEventListener("click", () => {
    const caption = $("figcaption",clip.closest("figure"));
    if (clip.hasAttribute("data-episode")) {
      const task = $("span",caption).textContent.split(" · ")[0];
      playVideo($("strong",caption).textContent+" · "+task,clip.src,0,true);
      return;
    }
    playVideo(all("strong,span",caption).map(n=>n.textContent).join(" · "),clip.src,clip.currentTime);
  });
}
$("[data-full-video]").addEventListener("click",e=>{
  e.preventDefault();
  playVideo("KRUG · Video",e.currentTarget.href);
});
for (const link of all(".diagram a")) {
  link.addEventListener("click",e=>{
    e.preventDefault();
    const img = new Image();
    img.src = link.href;
    img.alt = $("img",link).alt;
    img.addEventListener("click",()=>img.classList.toggle("zoom"));
    showViewer($("h3",link.closest("article")).textContent,img);
  });
}
$("#close").onclick = () => dialog.close();
dialog.addEventListener("click",e=>{
  if(e.target === dialog) dialog.close();
});
dialog.addEventListener("close",()=>{
  const player = $("video",media);
  if (player) {
    player.pause();
    player.removeAttribute("src");
    player.load();
  }
  media.replaceChildren();
  updateClips();
});

// Task averages in Tables 1–3. Each bar uses the same 0–100 percent scale.
const charts = {
  clean:["Clean",["π₀.₅","X-VLA","Motus","LingBot-VA","KRUG"],[82.74,72.80,88.66,92.90,92.76],2],
  random:["Randomized",["π₀.₅","X-VLA","Motus","LingBot-VA","KRUG"],[76.76,72.84,87.02,91.50,91.82],2],
  dex:["Mean success rate",["DP-T","π₀.₅","DECO","KRUG"],[33.2,45.5,56.4,60.4],1],
  real:["Mean success rate",["VPP","π₀.₅","KRUG"],[46,42,76],0],
  tasks:["KRUG by task",["Bottle to Bin","Tissue to Drawer","Transfer Milk","Stack Ladles","Cup to Coaster"],[80,70,90,60,80],0]
};
for (const container of all("[data-chart]")) {
  const key = container.dataset.chart;
  const [name,labels,values,precision] = charts[key];
  container.innerHTML = `<div class="chartname">${name}</div>` + labels.map((label,i) =>
    `<div class="line ${label==="KRUG" || key==="tasks" ? "ours":""}">
      <span>${label}</span><span class="track" aria-hidden="true"><i class="bar" style="width:${values[i]}%"></i></span>
      <span>${values[i].toFixed(precision)}%</span></div>`
  ).join("");
}
for (const group of all("#results .switcher")) {
  const buttons = all("button",group);
  function select(current) {
    buttons.forEach(btn => {
      btn.setAttribute("aria-pressed",String(current === btn));
      btn.setAttribute("aria-controls",btn.dataset.panel);
      document.getElementById(btn.dataset.panel).hidden = current !== btn;
    });
  }
  buttons.forEach((btn,i) => {
    btn.onclick = () => select(btn);
    btn.onkeydown = event => {
      if (!["ArrowLeft","ArrowRight"].includes(event.key)) return;
      event.preventDefault();
      const next = buttons[(i+(event.key==="ArrowRight"?1:-1)+buttons.length)%buttons.length];
      next.focus();
      select(next);
    };
  });
  select(buttons[0]);
}
const links = all("nav a");
function updateSection() {
  let current;
  for (const a of links) {
    if ($(a.hash).getBoundingClientRect().top < 140) current = a;
    a.removeAttribute("aria-current");
  }
  if (innerHeight + scrollY >= document.documentElement.scrollHeight-2) current = links.at(-1);
  if(current) current.setAttribute("aria-current","location");
}
addEventListener("scroll",updateSection,{passive:true});
updateSection();

// Keep touch swipes and the mobile rollout selector in sync.
const dots = all("#dots button");
const strip = $(".clips");
function selectDot() {
  const mid = strip.getBoundingClientRect().left + strip.clientWidth / 2;
  const distances = clips.map(clip => {
    const r = clip.getBoundingClientRect();
    return Math.abs(r.left + r.width / 2 - mid);
  });
  const index = distances.indexOf(Math.min(...distances));
  dots.forEach((dot,i) => dot.setAttribute("aria-pressed",String(i===index)));
}
dots.forEach((dot,i) => {
  dot.onclick = () => {
    const r = clips[i].getBoundingClientRect();
    const offset = r.left - strip.getBoundingClientRect().left + (r.width-strip.clientWidth)/2;
    strip.scrollBy({left:offset,behavior:matchMedia("(prefers-reduced-motion: reduce)").matches?"auto":"smooth"});
  };
});
strip.addEventListener("scroll",selectDot,{passive:true});
window.addEventListener("resize",selectDot);
if (matchMedia("(max-width:620px)").matches) selectDot();

// Pause offscreen videos and keep the enlarged view on the same frame.
const noMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
let enlarged = null;
const groups = [];
function attachPlayers(area,button,players,label) {
  const group = {area,button,players,label,on:!noMotion,shown:false};
  groups.push(group);
  button.onclick = () => {
    group.on = players.every(player=>player.paused);
    syncGroups();
  };
  function state() {
    const running = players.some(player=>!player.paused);
    $("span",button).textContent = running ? "Pause" : "Play";
    $("use",button).setAttribute("href",running?"#pause":"#play");
    button.setAttribute("aria-label",(running?"Pause ":"Play ")+label);
  }
  players.forEach(player=>{
    player.addEventListener("play",state);
    player.addEventListener("pause",state);
    player.addEventListener("error",state);
  });
  state();
  new IntersectionObserver(([entry])=>{
    group.shown = entry.isIntersecting;
    syncGroups();
  },{threshold:0}).observe(area);
  return group;
}
function syncGroups() {
  for (const group of groups) {
    const onscreen = dialog.open ? Boolean(enlarged && group.area===enlarged.area) : group.shown;
    for (const player of group.players) {
      if (onscreen && player.dataset.src && player.getAttribute("src")!==player.dataset.src) {
        player.src = player.dataset.src;
        player.load();
      }
      if (onscreen && !document.hidden && group.on && player.getAttribute("src")) {
        player.muted=true;
        if (player.paused) player.play().catch(()=>{});
      } else player.pause();
    }
  }
}
document.addEventListener("visibilitychange",syncGroups);
dialog.addEventListener("opened",syncGroups);

dialog.addEventListener("close",()=>{
  if(enlarged) {
    enlarged.area.after(enlarged.controls);
    enlarged=null;
    dialog.classList.remove("focus-mode");
    dialog.style.removeProperty("--modal-width");
  }
  syncGroups();
});
for (const group of all(".sim-group")) {
  const label = $("h3",group).textContent;
  const players = all("video",group);
  attachPlayers($(".sim-pair",group),$(".toggle",group),players,label+" rollouts");
  for (const video of players) {
    const caption = $("figcaption",video.closest("figure"));
    const title = [label, ...all("span,strong",caption).map(node=>node.textContent)].join(" · ");
    video.parentElement.onclick = () => playVideo(title,video.dataset.src,0,true);
  }
}
const realVideos=all(".pair video");
attachPlayers($(".pair"),$("#playreal"),realVideos,"real robot rollouts");
const realChoices=all(".choices button");
realChoices.forEach(choice=>{
  choice.onclick=()=>{
    realChoices.forEach(b=>b.setAttribute("aria-pressed",String(b===choice)));
    $("#real-instruction").textContent=choice.dataset.instruction;
    realVideos.forEach((v,i)=>{
      const path="assets/real/"+choice.dataset.key+"-"+(i+1);
      v.poster=path+".jpg";
      v.dataset.src=path+".mp4";
      v.src=v.dataset.src;
      v.load();
    });
    syncGroups();
  };
});
realVideos.forEach((v,i)=>v.parentElement.onclick=()=>{
  const name=$('.choices [aria-pressed="true"]').textContent;
  playVideo(name+" · Rollout "+(i+1)+" · 7×",v.dataset.src,v.currentTime);
});
// Every row uses one packed video, so the five modalities share a playback clock.
const flowColorStrength = 0.40;
for(const card of all(".explorer")){
  const area=$(".streams",card);
  const seq=$(".sequence",area);
  const columns=Number(card.dataset.layout);
  const rows=Math.ceil(5/columns);
  function drawPanel(canvas,source,i){
    const w=(source.videoWidth||source.naturalWidth)/columns;
    const h=(source.videoHeight||source.naturalHeight)/rows;
    if(!w||!h)return;
    if(canvas.width!==w || canvas.height!==h){canvas.width=w;canvas.height=h;}
    const ctx=canvas.getContext("2d",{alpha:false});
    // Flow encodes zero motion as white. Reduce only the distance to white,
    // keeping hue and the original frames intact in both gallery and viewer.
    if(i===4){
      ctx.fillStyle="#fff";
      ctx.fillRect(0,0,w,h);
      ctx.globalAlpha=flowColorStrength;
    }
    ctx.drawImage(source,(i%columns)*w,Math.floor(i/columns)*h,w,h,0,0,w,h);
    ctx.globalAlpha=1;
  }
  const tiles=all(".modality",area);
  const slider=$(".frame",card);
  const time=$(".time",card);
  const controls=$(".scrub",card);
  const dataset=$(".source",card.closest(".prediction-group")).textContent;
  const task=$("h5",card).textContent;
  const fps=Number(card.dataset.fps);
  const count=Number(slider.max);
  const group=attachPlayers(area,$(".toggle",controls),[seq],task+" predictions");
  function paint(source) {
    tiles.forEach((tile,i)=>drawPanel($("canvas",tile),source,i));
    if(enlarged?.area===area) {
      drawPanel(enlarged.predictedRGB,source,0);
      drawPanel(enlarged.canvas,source,enlarged.index);
    }
  }
  function report(n) {
    n=Math.min(count,Math.max(1,n));
    slider.value=n;
    slider.style.setProperty("--played",(n-1)/(count-1)*100+"%");
    time.value="Frame "+n+" / "+count;
  }
  function show(t) {
    if(seq.readyState<2 || seq.seeking)return;
    paint(seq);
    report(1+Math.floor(t*fps+.00001));
  }
  const poster=new Image();
  poster.onload=()=>{if(seq.readyState<2)paint(poster);};
  poster.src=seq.poster;
  report(1);
  if("requestVideoFrameCallback" in seq){
    const callback=(now,frame)=>{
      show(frame.mediaTime);
      seq.requestVideoFrameCallback(callback);
    };
    seq.requestVideoFrameCallback(callback);
  }else{
    const tick=()=>{
      if(seq.paused)return;
      show(seq.currentTime);
      requestAnimationFrame(tick);
    };
    seq.addEventListener("playing",tick);
  }
  for(const event of ["loadeddata","seeked","pause"])seq.addEventListener(event,()=>show(seq.currentTime));
  slider.addEventListener("input",()=>{
    const n=Number(slider.value);
    group.on=false;
    seq.pause();
    report(n);
    const seek=()=>{seq.currentTime=(n-1+.1)/fps;};
    if(seq.readyState>=1)seek();
    else seq.addEventListener("loadedmetadata",seek,{once:true});
  });

  tiles.forEach((tile,index)=>{
    tile.onclick=()=>{
      const frame=document.createElement("div");
      frame.className="focus-frame";
      const compare=document.createElement("div");
      compare.className="comparison";
      const build=(i)=>{
        const box=document.createElement("figure");
        const title=document.createElement("figcaption");
        const canvas=document.createElement("canvas");
        const c=$("canvas",tiles[i]);
        canvas.width=c.width;
        canvas.height=c.height;
        canvas.getContext("2d",{alpha:false}).drawImage(c,0,0);
        title.textContent=$("strong",tiles[i]).textContent;
        box.append(title,canvas);
        compare.append(box);
        return canvas;
      };
      const predictedRGB=build(0);
      const paired=index || 1;
      const canvas=build(paired);
      const legend=document.createElement("div");
      legend.className="depth-key";
      const ramp=document.createElement("span");
      ramp.setAttribute("aria-hidden","true");
      legend.append("Near",ramp,"Far");
      canvas.after(legend);
      legend.hidden=paired!==1;
      const toggle=document.createElement("div");
      toggle.className="compare-tabs";
      toggle.setAttribute("role","group");
      toggle.setAttribute("aria-label","Compare predictions with predicted RGB");
      const source=document.createElement("p");
      source.className="spec";
      source.textContent="KRUG · Stage "+card.dataset.stage+" · "+predictedRGB.width+" × "+predictedRGB.height+" per view";
      const text=$("q",card).cloneNode(true);
      for(const [i,btn] of tiles.entries()){
        if(!i)continue;
        const b=document.createElement("button");
        b.type="button";
        b.textContent=$("strong",btn).textContent;
        b.setAttribute("aria-pressed",String(i===paired));
        b.onclick=()=>{
          enlarged.index=i;
          legend.hidden=i!==1;
          canvas.previousElementSibling.textContent=b.textContent;
          canvas.getContext("2d",{alpha:false}).drawImage($("canvas",btn),0,0);
          for(const other of toggle.children) other.setAttribute("aria-pressed",String(other===b));
        };
        toggle.append(b);
      }
      frame.append(toggle,compare,controls,text,source);
      enlarged={area,controls,canvas,predictedRGB,index:paired};
      dialog.classList.add("focus-mode");
      dialog.style.setProperty("--modal-width",Math.min(1560,2*Math.max(390,predictedRGB.width)+78)+"px");
      showViewer([dataset,task].join(" · "),frame);
    };
  });
}
