(() => {
  'use strict';
  const q=s=>document.querySelector(s);
  const study=q('#study'), stage=q('.stage'), well=q('.illustration');
  const canvas=q('#space'), region=q('#orbit'), play=q('#run-scene');
  const modes=[...document.querySelectorAll('#modes button')];
  const header=q('header'), dialog=q('#viewer'), reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
  const initial=-.852, intervalMs=1500;
  const orbit=t=>.162*Math.sin(t*.294)+.087*(1-Math.cos(t*.294));
  const drift=t=>[.148*Math.sin(t*.706-1.35)-.02,.018+.11*Math.cos(t*.974-.84)];
  const s={clock:0,steer:drift(0),channel:[0,1,0,0],angle:initial,pitch:.376};
  let mode=0, running=!reduced.matches, cycling=true, elapsedMs=0, last=0, frame=0;
  let pointer=null, drag=null, target=initial, visible=true, engine=null, releaseTimer;
  const touchScreen=matchMedia('(pointer: coarse)');
  function hint(){
    q('.aside span').textContent=!engine?'3D illustration':
      touchScreen.matches?'Touch to move the bubble':'Move the bubble · Drag to rotate';
  }
  touchScreen.addEventListener('change',hint);
  function init(){
    try{engine=window.KrugStudio(canvas,window.KRUG_SCENE);}
    catch(e){console.warn('Unable to initialise 3D rendering.',e);}
    study.toggleAttribute('data-still',!engine);
    hint();
    region.tabIndex=engine?0:-1;
    wake();
  }
  function resize(){
    const a=stage.getBoundingClientRect(),b=well.getBoundingClientRect();
    const dpr=clamp(Math.min(devicePixelRatio,Math.sqrt(3200000/(a.width*a.height))),1,2);
    const mobile=innerWidth<=900, margin=mobile?48:52;
    const scale=Math.min(b.width*(mobile?.786:.81),(b.height-margin)*.84,690)*dpr;
    for(const [prop,value] of Object.entries({top:b.top-a.top,left:b.left-a.left,width:b.width,height:b.height}))
      study.style.setProperty('--art-'+prop,value+'px');
    Object.assign(s,{w:Math.round(a.width*dpr),h:Math.round(a.height*dpr),dpr,scale,
      cx:(b.left-a.left+b.width*.5)*dpr,cy:(a.bottom-b.bottom+(b.height+margin)*.5)*dpr+.065*scale});
    wake();
  }
  function sync(){
    const title=running?'Pause motion':'Play motion';
    play.title=title;play.setAttribute('aria-label',title);
    q('#run-scene use').setAttribute('href',running?'#pause':'#play');
    modes.forEach((m,i)=>{
      const held=!cycling && i===mode;
      m.setAttribute('aria-pressed',String(i===mode));
      m.toggleAttribute('data-held',held);
      const label=m.getAttribute('aria-label') || m.textContent;
      m.title=held?'Select again to resume cycling':'Select to hold '+label.toLowerCase();
    });
    wake();
  }
  function wake(){
    if(engine && s.w && visible && !document.hidden && !dialog.open && !frame)
      frame=requestAnimationFrame(draw);
  }
  function draw(now){
    frame=0;
    if(!engine||!visible||document.hidden||dialog.open){last=0;return;}
    const ms=last?now-last:0;
    if(ms>0&&ms<25&&!pointer&&!drag&&running){wake();return;}
    last=now;
    const dt=Math.min(ms/1000,.08);
    if(running){
      s.clock+=dt;
      // Keep the transfer in view. Dragging still allows a full turn.
      if(!drag || drag.touch){
        const turn=orbit(s.clock)-orbit(s.clock-dt);
        target+=turn;
        s.angle+=turn;
      }
      if(cycling){
        elapsedMs+=ms;
        if(elapsedMs>=intervalMs){
          mode=(mode+Math.floor(elapsedMs/intervalMs))%modes.length;
          elapsedMs%=intervalMs;
          sync();
        }
      }
    }
    const aim=pointer || drift(s.clock);
    let moving=false;
    function follow(x,y,rate){
      if(reduced.matches || Math.abs(y-x)<.0003)return y;
      moving=true;
      return x+(y-x)*(1-Math.exp(-Math.max(.012,dt)*rate));
    }
    for(let i=0;i<2;i++)s.steer[i]=follow(s.steer[i],aim[i],pointer?13:4.3);
    for(let i=1;i<=3;i++)s.channel[i]=follow(s.channel[i],Number(mode===i-1),13);
    const delta=target-s.angle;
    s.angle=follow(s.angle,s.angle+Math.atan2(Math.sin(delta),Math.cos(delta)),15);
    engine.draw(s);
    if(running||moving)wake();else last=0;
  }
  modes.forEach((button,i)=>button.onclick=()=>{
    cycling=!cycling && mode===i;
    mode=i;elapsedMs=0;sync();
  });
  play.onclick=()=>{running=!running;last=0;sync();};
  function place(e){
    const box=canvas.getBoundingClientRect();
    const x=((e.clientX-box.left)*s.dpr-s.cx)/s.scale;
    const y=((box.bottom-e.clientY)*s.dpr-s.cy)/s.scale;
    pointer=[clamp(x,-.34,.34),clamp(y,-.325,.255)];wake();
  }
  function leave(){clearTimeout(releaseTimer);pointer=null;wake();}
  region.onpointerenter=e=>{if(e.pointerType==='mouse'&&!drag)place(e);};
  region.onpointermove=e=>{
    if(drag && drag.id===e.pointerId && !drag.touch){
      target=drag.angle-(e.clientX-drag.x)*3.15/(s.scale/s.dpr);
      wake();
    }else if(e.pointerType==='mouse'||drag)place(e);
  };
  region.onpointerdown=e=>{
    if(e.button!==0||drag)return;
    clearTimeout(releaseTimer);
    region.setPointerCapture(e.pointerId);
    drag={id:e.pointerId,angle:target,x:e.clientX,touch:e.pointerType!=='mouse'};
    if(drag.touch)place(e);else {pointer=null;wake();}
  };
  function end(e){
    if(drag?.id!==e.pointerId)return;
    const touch=drag.touch;drag=null;
    if(touch)releaseTimer=setTimeout(leave,1800);
    else if(e.type==='pointerup'&&region.matches(':hover'))place(e);
    else leave();
  }
  region.onpointerup=region.onpointercancel=region.onlostpointercapture=end;
  region.onpointerleave=e=>{if(!drag&&e.pointerType==='mouse')leave();};
  region.onblur=leave;
  region.ondblclick=()=>{target=initial;leave();};
  region.onkeydown=e=>{
    const d={ArrowUp:[0,1],ArrowDown:[0,-1],ArrowLeft:[-1,0],ArrowRight:[1,0]}[e.key];
    if(e.key==='Home'||e.key==='Escape'){e.preventDefault();target=initial;leave();return;}
    if(!d)return;
    e.preventDefault();
    if(e.shiftKey)target+=d[0]*.15;
    else {
      const [x,y]=pointer||s.steer;
      pointer=[clamp(x+d[0]*.045,-.34,.34),clamp(y+d[1]*.045,-.325,.255)];
    }
    wake();
  };
  canvas.addEventListener('webglcontextlost',e=>{
    e.preventDefault();engine=null;study.setAttribute('data-still','');
    hint();
  });
  canvas.addEventListener('webglcontextrestored',init);
  const resume=()=>{last=0;wake();};
  document.addEventListener('visibilitychange',resume);
  dialog.addEventListener('close',resume);
  reduced.addEventListener('change',()=>{running=!reduced.matches;last=0;sync();});
  new IntersectionObserver(([e])=>{visible=e.isIntersecting;resume();}).observe(stage);
  const size=new ResizeObserver(resize);size.observe(stage);size.observe(well);
  const highlight=()=>header.classList.toggle('scrolled',scrollY>2);
  addEventListener('scroll',highlight,{passive:true});
  highlight();resize();init();sync();
})();
