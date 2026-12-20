(() => {
  "use strict";
  const root = document.getElementById("lens");
  const get = selector => root.querySelector(selector);
  const video = get("video");
  video.defaultPlaybackRate = 0.765;
  const field = get(".kl-field");
  const frame = get(".kl-frame");
  const glass = get(".kl-glass");
  const label = get(".kl-label");
  const play = get(".kl-play");
  const buttons = [...root.querySelectorAll(".kl-views button")];
  const names = ["Depth", "Surface normals", "Segmentation", "Optical flow"];
  const hint = document.querySelector("#study .aside span");
  const touch = matchMedia("(pointer: coarse)");
  const dialog = document.getElementById("viewer");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const layer = get(".kl-layer");
  const lens = layer.getContext("2d");
  const tiles = [get(".kl-rgb"), ...root.querySelectorAll(".kl-thumb canvas")];
  const views = tiles.map(c => c.getContext("2d"));
  const period = 2000;
  const driftSpeed = 0.765;
  const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
  let mode = 0, held = false, elapsed = 0;
  let onscreen = false, playing = !reduced.matches, active = false;
  let raf = 0, last = 0, pointer = null, keys = false;
  let width = 0, height = 0, radius = 0;
  let x = .21, y = .52, targetX = x, targetY = y;

  // Render the opening on the lens clock. The RGB video stays on frame zero
  // during the reconstruction so the last point cloud and video agree.
  const surface = get(".kl-opening");
  const replay = get(".kl-replay");
  const choices = get(".kl-views");
  const dissolveStart = 1040, dissolveDuration = 1000;
  const timeSaved = 2520 - (dissolveStart + dissolveDuration);
  const introDuration = 4630 - timeSaved;
  let studio = null, opening = false, introTime = 0;
  const fade = v => (v = clamp(v,0,1), v*v*(3-2*v));
  function exitScene() {
    opening = false;
    choices.inert = false;
    if (studio) studio.dispose();
    studio = null;
    root.removeAttribute("data-opening");
    surface.width = surface.height = 1;
    replay.setAttribute("aria-label","Replay intro");
    replay.title = "Replay intro";
    for (const prop of ["--video-in","--ui-in","--lens-in"]) root.style.removeProperty(prop);
    last = 0;
  }
  function unavailable() {
    exitScene();
    replay.hidden = true;
  }
  function drawScene() {
    // Advance the scene clock only during the dissolve. Both ends retain normal speed.
    const ms = introTime + timeSaved * fade((introTime - dissolveStart) / dissolveDuration);
    root.style.setProperty("--video-in",fade((ms-3130)/1040));
    root.style.setProperty("--lens-in",fade((ms-3860)/760));
    root.style.setProperty("--ui-in",fade((ms-3640)/915));
    if (ms >= 3770 && choices.inert) choices.inert = false;
    if (ms < 4470) studio.draw(ms);
  }
  function startScene() {
    try {
      root.setAttribute("data-opening","");
      studio = window.KrugOpening?.(surface);
      if (!studio) return unavailable();
      introTime = elapsed = last = 0;
      opening = true;
      choices.inert = true;
      replay.setAttribute("aria-label","Skip intro");
      replay.title = "Skip intro";
      drawScene();
    } catch (error) {
      console.warn("Skipping the 3D intro",error);
      unavailable();
    }
  }
  function skipScene() {
    if (!opening) return;
    exitScene();
    sync();
  }
  surface.addEventListener("webglcontextlost",() => {
    unavailable();
    sync();
  });
  // One head-camera frame and its four maps share the same time and pixel grid.
  // The optical flow tile represents motion from this frame to the next.
  function reveal() {
    lens.drawImage(tiles[mode + 1], 0, 0);
  }
  function draw(source) {
    const w = (source.videoWidth || source.naturalWidth) / tiles.length;
    const h = source.videoHeight || source.naturalHeight;
    if (!w || !h) return;
    views.forEach((ctx, i) => ctx.drawImage(source, i*w, 0, w, h, 0, 0, 320, 240));
    reveal();
  }
  const poster = new Image();
  poster.onload = () => { if (video.readyState < 2) draw(poster); };
  poster.src = reduced.matches ? "motion/cans.jpg" : "motion/frame-zero.png";
  const paint = () => { if (video.readyState >= 2) draw(video); };
  video.addEventListener("loadeddata", paint);
  video.addEventListener("seeked", paint);
  video.addEventListener("pause", paint);
  if (video.requestVideoFrameCallback) {
    const paintFrame = () => {
      paint();
      video.requestVideoFrameCallback(paintFrame);
    };
    video.requestVideoFrameCallback(paintFrame);
  }

  function updateHint() {
    const action = touch.matches ? "Tap" : "Click";
    hint.textContent = held
      ? `${action} the locked modality to resume cycling`
      : `Move the lens · ${action} a modality to lock it`;
  }
  touch.addEventListener("change", updateHint);

  function show(index) {
    mode = index;
    label.textContent = names[index];
    layer.classList.toggle("is-mask", index === 2);
    buttons.forEach((button, i) => {
      const pinned = held && i === mode;
      button.toggleAttribute("data-held", pinned);
      button.setAttribute("aria-pressed", String(i === mode));
      button.title = pinned ? "Select again to resume cycling" : "Lock " + names[i];
    });
    updateHint();
    reveal();
    place();
  }
  buttons.forEach((button, i) => {
    button.addEventListener("click", () => {
      skipScene();
      held = !(held && mode === i);
      elapsed = 0;
      show(i);
    });
    button.addEventListener("keydown", e => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      e.preventDefault();
      skipScene();
      const next = (i + (e.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length;
      buttons[next].focus();
      held = true;
      elapsed = 0;
      show(next);
    });
  });

  function place() {
    if (!width || !height) return;
    const cx = width*x, cy = height*y;
    layer.style.clipPath = 'circle(' + radius + 'px at ' + cx + 'px ' + cy + 'px)';
    glass.style.transform = 'translate3d(' + (cx-radius) + 'px,' + (cy-radius) + 'px,0)';
    const pad = Math.min(86, width*.235);
    const ly = Math.min(cy+radius-14, height-21);
    const lx = clamp(cx, pad, width-pad-(ly>height-61 ? 50 : 0));
    label.style.transform = 'translate3d(' + Math.round(lx) + 'px,' + Math.round(ly) + 'px,0) translate(-50%,-50%)';
  }
  new ResizeObserver(() => {
    const r = field.getBoundingClientRect();
    width = r.width;
    height = r.height;
    radius = glass.getBoundingClientRect().width / 2;
    place();
  }).observe(field);

  // Visit each region in a shuffled order, with a new path on every pass.
  // A curved interpolation also makes the return from the cursor continuous.
  let regions = [], arc = null;
  function nextArc() {
    if (!regions.length) {
      regions = [0,1,2,3,4,5,6,7,8];
      for (let i = regions.length-1; i > 0; --i) {
        const j = Math.floor(Math.random()*(i+1));
        [regions[i],regions[j]] = [regions[j],regions[i]];
      }
    }
    const region = regions.pop();
    const u = clamp(.2 + .30*(region%3) + .09*(Math.random()-.5), .17, .83);
    const v = clamp(.255 + .245*Math.floor(region/3) + .10*(Math.random()-.5), .22, .78);
    const distance = Math.hypot(u-x, .75*(v-y));
    return { x, y, u, v, bend:(Math.random()-.5)*.55, time:0, duration:900+distance*2250 };
  }
  function drift(delta) {
    if (!arc || arc.time >= arc.duration) arc = nextArc();
    arc.time += delta;
    const t = (1-Math.cos(Math.PI*Math.min(1,arc.time/arc.duration)))/2;
    const curve = 4*t*(1-t)*arc.bend;
    const dx = arc.u-arc.x, dy = arc.v-arc.y;
    x = clamp(arc.x + t*dx - curve*dy, .01, .99);
    y = clamp(arc.y + t*dy + curve*dx, .01, .99);
    targetX = x;
    targetY = y;
  }
  function wake() {
    if (active && !raf) raf = requestAnimationFrame(tick);
  }
  function tick(now) {
    raf = 0;
    if (!active) return;
    const dt = last ? now-last : 0;
    last = now;
    if (opening) {
      if (playing) introTime += Math.min(dt,100);
      try {
        if (introTime >= introDuration) return skipScene();
        drawScene();
      } catch (error) {
        console.warn("Returning to lens",error);
        unavailable();
        return sync();
      }
      if (playing) wake();
      else last = 0;
      return;
    }
    const running = !video.paused && video.readyState >= 2;
    if (running && !video.requestVideoFrameCallback) paint();
    if (running && !held) {
      elapsed += dt;
      if (elapsed >= period) {
        show((mode + Math.floor(elapsed/period)) % buttons.length);
        elapsed %= period;
      }
    }
    if (pointer !== null || keys) {
      const ease = reduced.matches ? 1 : 1-Math.exp(-Math.max(dt,8)/38);
      x += ease*(targetX-x);
      y += ease*(targetY-y);
    } else if (running) {
      drift(Math.min(dt,70) * driftSpeed);
    }
    place();
    if (running || Math.abs(x-targetX)+Math.abs(y-targetY)>.0002) wake();
    else last = 0;
  }
  function follow(e) {
    if (!e.isPrimary) return;
    if (opening) return;
    const rect = field.getBoundingClientRect();
    pointer = e.pointerId;
    keys = false;
    arc = null;
    targetX = clamp((e.clientX-rect.left)/rect.width,0,1);
    targetY = clamp((e.clientY-rect.top)/rect.height,0,1);
    wake();
  }
  function release() {
    pointer = null;
    keys = false;
    targetX = x;
    targetY = y;
    arc = null;
    wake();
  }
  frame.addEventListener("pointerenter", follow);
  frame.addEventListener("pointermove", follow);
  field.addEventListener("pointerdown", e => {
    if (!e.isPrimary) return;
    skipScene();
    if (e.pointerType !== "mouse") field.setPointerCapture(e.pointerId);
    follow(e);
  });
  for (const type of ["pointercancel","pointerleave","pointerup"]) {
    frame.addEventListener(type, e => {
      if (e.pointerId !== pointer || (type === "pointerup" && e.pointerType === "mouse")) return;
      release();
    });
  }
  field.addEventListener("keydown", e => {
    if (e.key === "Escape") { skipScene(); return release(); }
    if (!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    skipScene();
    keys = true;
    arc = null;
    const step = e.shiftKey ? .13 : .05;
    targetX = clamp(targetX+step*((e.key==="ArrowRight")-(e.key==="ArrowLeft")),0,1);
    targetY = clamp(targetY+step*((e.key==="ArrowDown")-(e.key==="ArrowUp")),0,1);
    wake();
  });
  field.addEventListener("blur", () => { if (keys) release(); });

  function buttonState() {
    const paused = opening ? !playing : video.paused;
    const current = paused ? "Play animation" : "Pause animation";
    play.setAttribute("aria-label",current);
    play.title = current;
    play.classList.toggle("kl-on",!paused);
    wake();
  }
  function sync() {
    active = onscreen && !document.hidden && !dialog?.open;
    if (!active) {
      cancelAnimationFrame(raf);
      raf = last = 0;
      release();
    }
    if (active && playing) {
      if (!video.src) {
        if (opening) video.preload = "auto";
        video.src = video.dataset.src;
      }
      video.playbackRate = video.defaultPlaybackRate;
      video.muted = true;
      if (!opening && video.paused) video.play().catch(buttonState);
    } else video.pause();
    buttonState();
  }
  play.addEventListener("click", () => {playing = opening ? !playing : video.paused; sync();});
  replay.addEventListener("click", () => {
    if (opening) return skipScene();
    video.pause();
    if (video.readyState) video.currentTime = 0;
    playing = true;
    held = false;
    x = targetX = .21;
    y = targetY = .52;
    release();
    show(0);
    startScene();
    sync();
  });
  video.addEventListener("playing", buttonState);
  video.addEventListener("pause", buttonState);
  video.addEventListener("loadeddata", wake);
  function motionPreference() {
    if (reduced.matches) unavailable();
    else replay.hidden = !window.KrugOpening;
    playing = !reduced.matches;
    sync();
  }
  if (reduced.matches) unavailable();
  else startScene();
  reduced.addEventListener("change",motionPreference);
  document.addEventListener("visibilitychange",sync);
  if (dialog) new MutationObserver(sync).observe(dialog,{attributes:true,attributeFilter:["open"]});
  new IntersectionObserver(([entry]) => {
    onscreen = entry.isIntersecting;
    sync();
  }).observe(field);
  show(0);
})();
