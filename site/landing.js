(() => {
  "use strict";
  const E = window.PANDION_EPISODE;
  if (!E) return;

  // Video positions map to episode times exactly as site/render_media.cjs recorded them.
  const FPS = 24, HERO = { from: 1500, to: 2700, seconds: 24, poster: 2100 }, PANEL = { from: 0, to: E.horizon_s, seconds: 45, poster: 1800 };
  const T_END = E.horizon_s, CELL_HA = E.grid.cell_size_m ** 2 / 10000;
  const RUN_ORDER = ["learned", "rule", "none"];
  const COLORS = { water: "#4cc3e0", plumage: "#e9ece6" };
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const lastFrame = (clip) => clip.seconds * FPS - 1;
  const episodeTime = (clip, position) => clip.from + (Math.min(Math.floor(position * FPS + 0.01), lastFrame(clip)) / lastFrame(clip)) * (clip.to - clip.from);
  const videoTime = (clip, time) => (Math.round(((time - clip.from) / (clip.to - clip.from)) * lastFrame(clip)) + 0.5) / FPS; // middle of the frame

  const arrivals = {};
  for (const key of RUN_ORDER) arrivals[key] = E.runs[key].arrival.flat().filter((a) => a != null).sort((a, b) => a - b);
  const areaAt = (key, time) => {
    const sorted = arrivals[key];
    let lo = 0, hi = sorted.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] <= time) lo = m + 1; else hi = m; }
    return Math.round(lo * CELL_HA);
  };
  const fmt = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s) % 60).padStart(2, "0")}`;

  /** Load a clip. A clip taken whole can be sought on servers without byte ranges (python -m http.server);
   * otherwise it streams, and plays as soon as its first seconds are here. */
  async function load(video, name, whole = true) {
    let url = `media/${name}.mp4`;
    if (whole && location.protocol !== "file:") {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`${url}: ${response.status}`);
      url = URL.createObjectURL(await response.blob());
    }
    await new Promise((ok, fail) => {
      video.addEventListener("loadeddata", ok, { once: true });
      video.addEventListener("error", () => fail(new Error(`${name}: cannot be played`)), { once: true });
      video.preload = "auto"; video.src = url; video.load();
    });
  }
  const whenNear = (element, margin, start) => {
    const seen = new IntersectionObserver(([e]) => { if (e.isIntersecting) { seen.disconnect(); start(); } }, { rootMargin: margin });
    seen.observe(element);
  };

  // ---------- hero ----------
  // The panels wait for the hero, so that they do not share a slow link with it. They stop waiting when it can
  // play through, fails, stops receiving data or leaves the screen, and when the reader is already at them.
  const HERO_STALL_MS = 5000;
  let releasePanels;
  const heroSettled = new Promise((ok) => { releasePanels = ok; });
  const hero = document.getElementById("hero-video"), hTime = document.getElementById("h-time"), hArea = document.getElementById("h-area");
  const heroPlay = document.getElementById("hero-play");
  let heroReady = false, heroSeen = true, heroPlaying = !reduceMotion;
  const runHero = () => {
    if (!heroReady) return;
    if (heroSeen && heroPlaying) hero.play().catch(() => {});
    else hero.pause();
  };
  heroPlay.addEventListener("click", () => {
    heroPlaying = !heroPlaying;
    heroPlay.textContent = heroPlaying ? "Pause preview" : "Play preview";
    runHero();
  });
  const heroFigures = (time) => { hTime.textContent = fmt(time); hArea.textContent = areaAt("learned", time); };
  heroFigures(HERO.poster);
  if (reduceMotion) releasePanels();
  else {
    let stall, got = -1;
    const awaitData = () => { // only more video counts: a connection that is cut and retried also reports progress
      const end = hero.buffered.length ? hero.buffered.end(hero.buffered.length - 1) : 0;
      if (end > got) { got = end; clearTimeout(stall); stall = setTimeout(releasePanels, HERO_STALL_MS); }
    };
    hero.addEventListener("progress", awaitData);
    hero.addEventListener("canplaythrough", releasePanels);
    hero.addEventListener("error", () => { // back to the poster and its figures
      releasePanels();
      heroReady = false; heroPlay.hidden = true; heroFigures(HERO.poster);
      hero.removeAttribute("src"); hero.load();
    });
    // The hero only plays forward and starts again, so it can stream.
    whenNear(hero, "0px", () => {
      awaitData();
      load(hero, "hero", false).then(() => { heroReady = true; heroPlay.hidden = false; runHero(); }).catch(() => {});
    });
    new IntersectionObserver(([e]) => {
      heroSeen = e.isIntersecting;
      if (!heroSeen) releasePanels();
      runHero();
    }).observe(hero);
    hero.addEventListener("ended", () => { // fade through dark instead of jumping back
      hero.classList.add("turning");
      setTimeout(() => {
        if (heroPlaying) { hero.currentTime = 0; runHero(); }
        hero.classList.remove("turning");
      }, 650);
    });
  }

  // ---------- comparison ----------
  const panels = [...document.querySelectorAll(".panel video")].map((video) => ({ key: video.dataset.run, video, live: document.querySelector(`[data-live="${video.dataset.run}"]`) }));
  const lead = panels[0].video, compare = document.querySelector(".panels");
  const scrub = document.getElementById("scrub"), clock = document.getElementById("clock"), playBtn = document.getElementById("play");
  let t = PANEL.poster, playing = !reduceMotion, ready = false, seen = false, holdUntil = 0;

  const curves = document.getElementById("curves"), cctx = curves.getContext("2d");
  const maxHa = Math.max(...RUN_ORDER.map((k) => E.runs[k].final_ha));
  function drawCurves() {
    const r = curves.getBoundingClientRect(), d = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(r.width * d), h = Math.round(r.height * d);
    if (!w) return;
    if (curves.width !== w || curves.height !== h) { curves.width = w; curves.height = h; }
    cctx.fillStyle = "#0f141b"; cctx.fillRect(0, 0, w, h);
    const cx = (t / T_END) * w;
    cctx.fillStyle = "rgba(233,236,230,0.05)"; cctx.fillRect(0, 0, cx, h);
    for (const k of ["none", "rule", "learned"]) {
      cctx.beginPath();
      for (let s = 0; s <= 160; s++) {
        const tt = (s / 160) * T_END, y = h - 6 * d - (areaAt(k, tt) / maxHa) * (h - 12 * d);
        s ? cctx.lineTo((tt / T_END) * w, y) : cctx.moveTo(0, y);
      }
      cctx.strokeStyle = k === "learned" ? COLORS.water : k === "rule" ? "rgba(233,236,230,0.6)" : "rgba(255,107,44,0.75)";
      cctx.setLineDash(k === "learned" ? [] : [d * (k === "rule" ? 6 : 2), 3 * d]);
      cctx.lineWidth = (k === "learned" ? 2 : 1.25) * d; cctx.stroke();
    }
    cctx.fillStyle = COLORS.plumage; cctx.fillRect(Math.round(cx) - d, 0, 2 * d, h);
  }
  function figures() {
    for (const p of panels) p.live.textContent = areaAt(p.key, t);
    clock.textContent = fmt(t); scrub.value = String(Math.round(t));
    scrub.setAttribute("aria-valuetext", `${Math.floor(t / 60)} minutes ${Math.floor(t) % 60} seconds`);
    drawCurves();
  }
  function seek(time) {
    t = time; holdUntil = 0;
    if (ready) for (const p of panels) p.video.currentTime = videoTime(PANEL, t);
    figures();
  }
  function run() { // play only what is wanted and on screen
    if (ready) for (const p of panels) { if (playing && seen && !holdUntil) p.video.play().catch(() => {}); else p.video.pause(); }
  }
  function setPlaying(v) {
    playing = v; playBtn.classList.toggle("paused", !v);
    playBtn.setAttribute("aria-label", v ? "Pause replay" : "Play replay");
    if (v && t >= T_END - 1) seek(0);
    holdUntil = 0; run();
  }
  playBtn.addEventListener("click", () => setPlaying(!playing));
  scrub.addEventListener("pointerdown", () => setPlaying(false));
  scrub.addEventListener("input", () => { if (playing) setPlaying(false); seek(Number(scrub.value)); });
  playBtn.disabled = scrub.disabled = true; // until the clips are here the posters show minute 30

  whenNear(compare, "0px", releasePanels);
  whenNear(compare, "600px", () => heroSettled.then(() => Promise.all(panels.map((p) => load(p.video, p.key)))).then(() => {
    ready = true; playBtn.disabled = scrub.disabled = false; seek(reduceMotion ? T_END : 1200); run(); // open mid-episode so the fire is already visible
  }).catch(() => {
    setPlaying(false);
    for (const {video} of panels) {
      video.removeAttribute("src"); video.load();
    }
    const status = document.getElementById("clip-status");
    status.hidden = false; status.textContent = "Video unavailable. The posters and figures show minute 30.";
  }));
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; run(); }).observe(compare);

  const bar = document.querySelector(".bar");
  const onScroll = () => bar.classList.toggle("solid", window.scrollY > 24);
  addEventListener("scroll", onScroll, { passive: true }); onScroll();
  addEventListener("resize", drawCurves);

  function frame(now) {
    if (heroReady && heroSeen) heroFigures(episodeTime(HERO, hero.currentTime));
    if (ready && playing && seen) {
      if (holdUntil) { if (now >= holdUntil) { seek(0); run(); } }
      else {
        const previous = t;
        t = episodeTime(PANEL, lead.currentTime);
        for (const p of panels.slice(1)) if (!p.video.seeking && Math.abs(p.video.currentTime - lead.currentTime) > 0.1) p.video.currentTime = lead.currentTime;
        if (lead.ended || t >= T_END) { t = T_END; holdUntil = now + 3500; }
        if (t !== previous) figures();
      }
    }
    requestAnimationFrame(frame);
  }
  if (reduceMotion) setPlaying(false);
  figures();
  requestAnimationFrame(frame);
})();
