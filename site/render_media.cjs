/* Record the project-page videos from the 3D viewer: node site/render_media.cjs [NAME ...] [--still SECONDS]
 *
 * Reads site/viewer.html and writes site/media/NAME.mp4 and NAME.jpg for hero, learned, rule and none.
 * Needs Playwright, Chrome with a GPU and ffmpeg. Each frame draws the recorded state at one episode time,
 * so a video position maps to an episode time: see CLIPS (site/landing.js uses the same numbers).
 */
const {chromium} = require('playwright');
const {spawn} = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

const FPS = 24, PANEL = {width: 640, height: 640, from: 0, to: 3600, seconds: 45, crf: 32, key: 120, poster: 1800, thin: 0.85,
  view: () => ({x: 1560, y: 2230, distance: 4700, polar: 50, azimuth: -34})};
const CLIPS = {
  hero: {policy: 'Geographic PPO', width: 1600, height: 900, from: 1500, to: 2700, seconds: 24, crf: 32, key: 240, poster: 2100, thin: 0,
    view: (k) => ({x: 1060 + 60 * k, y: 3900, distance: 3500 - 250 * k, polar: 75 - 2 * k, azimuth: -52 + 10 * k})},
  learned: {policy: 'Geographic PPO', ...PANEL}, rule: {policy: 'blind_hold_aware_heuristic', ...PANEL}, none: {policy: 'no_intervention', ...PANEL},
};

async function record(name, still) {
  const clip = CLIPS[name], out = path.join(__dirname, 'media');
  fs.mkdirSync(out, {recursive: true});
  const browser = await chromium.launch({headless: true, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'],
    ...(process.env.PANDION_CHROMIUM_EXECUTABLE ? {executablePath: process.env.PANDION_CHROMIUM_EXECUTABLE} : {})});
  try {
    const page = await browser.newPage({viewport: {width: 900, height: 600}, deviceScaleFactor: 2});
    await page.goto(pathToFileURL(path.join(__dirname, 'viewer.html')).href);
    await page.waitForFunction(() => { const land = window.PandionViewer?.views[0].renderer.terrain; return land?.isLandscape && land.trees && land.data.far.ready; });
    await page.evaluate((clip) => {
      const index = REPLAYS.findIndex((r) => r.policy === clip.policy), select = document.getElementById('policy-select');
      select.value = String(index); select.dispatchEvent(new Event('change', {bubbles: true}));
      window.requestAnimationFrame = () => 0;                       // the viewer's own loop stops here
      const host = document.createElement('div');
      host.style.cssText = `position:fixed;left:0;top:0;width:${clip.width}px;height:${clip.height}px`; document.body.append(host);
      window.studio = new PandionScene3D(host); studio.setReplay(REPLAYS[index], 1);
      const smoke = studio.terrain.smoke.material; smoke.uniforms = {...smoke.uniforms, uFlat: {value: clip.thin}};   // thinner smoke where the outline has to be compared
      window.drawAt = (time, wall, view) => {
        const slider = document.getElementById('time-slider'), source = PandionViewer.views[0].renderer;
        slider.value = String(time); slider.dispatchEvent(new Event('input', {bubbles: true}));
        const layers = {...source.state.layers, labels: false, reports: false, limit: false, contours: false, grid: false};
        if (REPLAYS[index].policy === 'no_intervention') layers.track = false;   // that run records parked aircraft
        studio.setState({...source.state, now: time, layers}, source.fire);
        const polar = view.polar * Math.PI / 180, azimuth = view.azimuth * Math.PI / 180, target = studio.world(view.x, view.y);
        studio.transition = null; studio.controls.enableDamping = false; studio.controls.maxDistance = 1e5; studio.controls.target.copy(target);
        studio.camera.position.set(target.x + Math.sin(azimuth) * Math.sin(polar) * view.distance, target.y + Math.cos(polar) * view.distance, target.z + Math.cos(azimuth) * Math.sin(polar) * view.distance);
        for (const craft of studio.aircraftVisuals.values()) for (const mark of [craft.label.sprite, craft.leader, craft.nadir, craft.trail, craft.groundTrack]) mark.visible = false;
        studio.frame(wall);
        return studio.canvas.toDataURL('image/jpeg', 0.95).split(',')[1];
      };
    }, {policy: clip.policy, thin: clip.thin, width: clip.width, height: clip.height});
    const draw = async (time, wall, k) => Buffer.from(await page.evaluate(([t, w, v]) => drawAt(t, w, v), [time, wall, clip.view(k)]), 'base64');
    const encode = (input, args, file) => {
      const p = spawn('ffmpeg', ['-y', '-loglevel', 'error', ...input, '-i', '-', '-vf', `scale=${clip.width}:${clip.height}:flags=lanczos`, ...args, path.join(out, file)], {stdio: ['pipe', 'inherit', 'inherit']});
      return {pipe: p.stdin, done: new Promise((ok, fail) => p.on('close', (code) => (code ? fail(new Error(`ffmpeg ${code}`)) : ok())))};
    };
    const picture = async (time, file) => {
      const k = (time - clip.from) / (clip.to - clip.from), jpg = encode(['-f', 'image2pipe', '-c:v', 'mjpeg'], ['-frames:v', '1', '-q:v', '4'], file);
      await draw(time, 60000 + k * clip.seconds * 1000, k);
      jpg.pipe.end(await draw(time, 60000 + k * clip.seconds * 1000, k)); await jpg.done;
    };
    if (still !== null) { await picture(still, `${name}-${still}.jpg`); return; }
    await picture(clip.poster, `${name}.jpg`);
    const film = encode(['-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg'],
      ['-c:v', 'libx264', '-preset', 'slow', '-crf', String(clip.crf), '-pix_fmt', 'yuv420p', '-g', String(clip.key), '-movflags', '+faststart', '-an'], `${name}.mp4`);
    const frames = clip.seconds * FPS;
    for (let i = 0; i < frames; i++) {
      const k = i / (frames - 1), jpg = await draw(clip.from + k * (clip.to - clip.from), 60000 + i / FPS * 1000, k);
      if (!film.pipe.write(jpg)) await new Promise((ok) => film.pipe.once('drain', ok));
    }
    film.pipe.end(); await film.done;
  } finally { await browser.close(); }
}

const args = process.argv.slice(2), at = args.indexOf('--still'), still = at < 0 ? null : Number(args.splice(at, 2)[1]);
Promise.all((args.length ? args : Object.keys(CLIPS)).map((name) => record(name, still))).catch((error) => { console.error(error); process.exitCode = 1; });
