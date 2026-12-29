// Browser checks for replays drawn inside their real surroundings (pandion.landscape).
const {launch, quietLoop, settle} = require('./browser_helpers.cjs');
const {execFileSync} = require('node:child_process');
const {createServer} = require('node:http');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const assert = require('node:assert/strict');

const fixture = `
import base64, sys
from pathlib import Path
sys.path.insert(0, 'tests')
from test_landscape import JPEG, replay, write_landscape
from pandion.viewer import build_viewer_html
folder = Path(sys.argv[1])
write_landscape(folder / 'x')
arrival = [[None] * 5 for _ in range(5)]
arrival[2][2], arrival[2][3], arrival[3][2] = 0.0, 20.0, 40.0
track = [dict(time_s=0, position_m=[250, 250], aircraft_index=0), dict(time_s=60, position_m=[4500, 250], aircraft_index=0),
         dict(time_s=120, position_m=[250, 250], aircraft_index=0)]
land = replay(display_imagery_id='test', arrival_time_s=arrival, aircraft_track=track, aircraft_initial_state=[dict(index=0, position_m=[250, 250], water_l=6137, capacity_l=6137)],
              drops=[dict(time_s=50, aircraft_index=0, water_l=6137, position_m=[450, 450], treated_cells=[[4, 4]])],
              decisions=[dict(time_s=50, aircraft_index=0, aircraft_water_l=0, order=dict(type='DROP', target_m=[450, 450]))])
plain = replay(scenario_id='plain', origin_m=[0, 0], arrival_time_s=arrival)
photo = 'data:image/jpeg;base64,' + base64.b64encode(JPEG).decode()
(folder / 'index.html').write_text(build_viewer_html([land, {**land, 'policy': 'ppo'}, plain],
    imagery={'test': {'png_data_uri': photo, 'collection': 'test'}}, landscape_dirs=[folder / 'x']), encoding='utf-8')
`;

// Inspect the scene at the exact render call, including calls made before the first animation frame.
function traceDraws() {
  window.landscapeDraws = [];
  Object.defineProperty(window, 'PandionScene3D', {configurable: true, set(Scene) {
    Object.defineProperty(window, 'PandionScene3D', {value: Scene, configurable: true, writable: true});
    const frame = Scene.prototype.frame;
    Scene.prototype.frame = function (...args) {
      const gl = this.renderer, render = gl.render;
      gl.render = (...scene) => {
        const t = this.terrain;
        const state = t.isLandscape
          ? (t.trees && t.textures.slice(0, 2).every(texture =>
              texture.image && gl.properties.get(texture).__version === texture.version) ? 'landscape' : 'dark')
          : this.state?.style === 'imagery' && !this.painter.bases.has('imagery') ? 'fuel-fallback' : 'preview';
        if (window.landscapeDraws.at(-1) !== state) window.landscapeDraws.push(state);
        return render.apply(gl, scene);
      };
      try { return frame.apply(this, args); } finally { gl.render = render; }
    };
  }});
}

(async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'pandion-landscape-'));
  let browser, server;
  try {
    execFileSync(process.env.PANDION_PYTHON || 'python3', ['-c', fixture, directory], {cwd: path.resolve(__dirname, '..')});
    browser = await launch();
    const page = await browser.newPage({viewport: {width: 800, height: 520}});
    await page.addInitScript(traceDraws);
    await quietLoop(page);
    const errors = [];
    page.on('pageerror', (e) => errors.push(String(e)));
    page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
    await page.goto(pathToFileURL(path.join(directory, 'index.html')).href);
    const scene = (body, argument) => page.evaluate(`(() => { const r = PandionViewer.views[0].renderer, a = ${JSON.stringify(argument ?? null)}; return (${body}); })()`);
    const slider = page.locator('#time-slider');
    const arrived = (target) => target.waitForFunction(() => PandionViewer.views[0].renderer.terrain.isLandscape && !document.getElementById('surroundings-status'));
    await arrived(page);
    await settle(page, 1);
    assert.deepEqual(await page.evaluate(() => landscapeDraws), ['landscape']);

    // The real ground continues past the simulated grid, at true scale, with its source on screen.
    assert.equal(await scene('r.terrain.isLandscape'), true);
    assert.ok(Math.abs(await scene('r.heightAt(400, 200) - r.heightAt(100, 200)') - 30) < 0.5);
    assert.ok(Math.abs(await scene('r.heightAt(5000, 200) - r.heightAt(100, 200)') - 490) < 1);
    assert.equal(await scene('r.heightAt(20000, 0)'), null);
    assert.equal(await page.locator('#relief-scale').inputValue(), '1');
    assert.match(await page.locator('#map-attribution').textContent(), /IGN/);

    // "Exact cells" draws the simulated cells; the smooth outline keeps to them and never moves the figures.
    const burned = () => scene('(() => { const d = r.terrain.entry.field.data; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] >= 128) n++; return n / 256; })()');
    await slider.fill('30'); await settle(page, 2);
    const smooth = await burned(), area = await page.locator('#live-area').textContent();
    assert.ok(smooth > 1 && smooth < 3, `smooth outline covers ${smooth} cells instead of about 2`);
    await page.locator('#legend summary').click();
    await page.locator('#layer-grid').check(); await settle(page, 2);
    assert.equal(await burned(), 2);
    assert.equal(await page.locator('#live-area').textContent(), area);
    assert.match(await page.locator('#terrain-color-key').textContent(), /2025-05.*illustrative/);
    assert.ok(await scene('r.terrain.flames.geometry.instanceCount') > 0);
    await page.locator('#layer-front').uncheck(); await settle(page, 2);
    assert.equal(await scene('r.terrain.flames.visible || r.terrain.smoke.visible'), false);
    await page.locator('#layer-front').check(); await page.locator('#layer-grid').uncheck();

    // Relief scaling and picking use the same ground.
    const before = await scene('r.heightAt(400, 400)');
    await page.selectOption('#relief-scale', '2'); await settle(page, 2);
    assert.ok(Math.abs(await scene('r.heightAt(400, 400)') - 2 * before) < 1e-3);
    await page.selectOption('#relief-scale', '1'); await settle(page, 2);
    assert.deepEqual(await scene(`(() => { const p = r.world(250, 350).project(r.camera), b = r.canvas.getBoundingClientRect();
      const hit = r.pick(b.left + (p.x + 1) / 2 * b.width, b.top + (1 - p.y) / 2 * b.height); return hit && [hit.row, hit.col]; })()`), [3, 2]);

    await page.locator('#legend summary').click();

    // The aircraft stays in view over real ground far outside the grid.
    await slider.fill('60'); await page.locator('#cam-chase').click(); await settle(page, 200);
    assert.equal(await scene('r.chaseOutside'), false);
    assert.ok(await scene('(() => { const p = r.aircraft.position.clone().project(r.camera); return Math.abs(p.x) < 1 && Math.abs(p.y) < 1 && p.z < 1; })()'));
    assert.ok(await scene('r.camera.position.y > r.heightAt(r.camera.position.x + r.W / 2, r.H / 2 - r.camera.position.z)'));

    // Top view is north-up after any other view, from the first frames of the move onwards.
    await page.locator('#view-2d').click();
    for (const frames of [4, 200]) {
      await settle(page, frames);
      const north = await scene('(() => { const a = r.world(250, 100).project(r.camera), b = r.world(250, 400).project(r.camera); return [b.x - a.x, b.y - a.y]; })()');
      assert.ok(Math.abs(north[0]) < 1e-3 && north[1] > 0, `top view is turned after ${frames} frames: ${north}`);
    }
    await page.locator('#view-3d').click();

    // Other scenarios keep the cut-out terrain, and coming back restores the landscape.
    await page.selectOption('#scenario-select', 'plain'); await settle(page, 3);
    assert.equal(await scene('!!r.terrain.isLandscape || r.openAir'), false);
    assert.equal(await page.locator('#limit-option').isVisible(), false);
    await page.selectOption('#scenario-select', 'land'); await settle(page, 3);
    assert.equal(await scene('r.terrain.isLandscape && r.openAir'), true);

    // Two compared policies share one view, and stopping motion freezes the picture.
    await page.locator('.nav-link[href="#comparacion"]').click(); await settle(page, 60);
    await page.setViewportSize({width: 320, height: 844});
    assert.equal(await page.evaluate(() => {
      const credit = document.getElementById('map-attribution'), key = document.getElementById('legend');
      return credit.scrollWidth <= credit.clientWidth && credit.getBoundingClientRect().bottom <= key.getBoundingClientRect().top;
    }), true, 'The photo credit is whole and above Map key on a small phone');
    await page.setViewportSize({width: 800, height: 520}); await settle(page, 3);
    assert.deepEqual(await page.evaluate(() => PandionViewer.views.map((v) => v.renderer.terrain.isLandscape)), [true, true]);
    await page.emulateMedia({reducedMotion: 'reduce'}); await settle(page, 5);
    assert.equal(await page.evaluate(() => { const r = PandionViewer.views[0].renderer; r.frame(1000); const a = r.canvas.toDataURL(); r.frame(9000); return a === r.canvas.toDataURL(); }), true);
    assert.deepEqual(errors, []);

    // The surroundings are the last script of the page: hold it back and use the page without them.
    const html = fs.readFileSync(path.join(directory, 'index.html'));
    const cut = html.indexOf('<script>PandionSurroundings(');
    assert.ok(cut > 0);
    let release;
    server = createServer((request, response) => {
      response.writeHead(200, {'Content-Type': 'text/html; charset=utf-8'});
      response.write(html.subarray(0, cut));
      release = () => response.end(html.subarray(cut));
    });
    await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
    const open = async () => {
      const early = await browser.newPage({viewport: {width: 800, height: 520}, reducedMotion: 'reduce'});
      await early.addInitScript(traceDraws);
      await quietLoop(early);
      early.on('pageerror', (e) => errors.push(String(e)));
      await early.goto(`http://127.0.0.1:${server.address().port}/`, {waitUntil: 'commit'});
      await early.waitForFunction(() => window.PandionViewer?.views.length && document.getElementById('surroundings-status'));
      return early;
    };
    // Where the camera is, over the middle of the fire's ground.
    const view = (target) => target.evaluate(() => {
      const r = PandionViewer.views[0].renderer, f = r.frameBounds, ground = r.heightAt(f.x, f.y), c = r.cameraState();
      return {mode: PandionViewer.cameraMode, zoom: c.zoom,
        at: [c.position.x, c.position.y - ground, c.position.z, c.target.x, c.target.y - ground, c.target.z].map((v) => Math.round(v))};
    });
    const controls = (target) => target.evaluate(() => Object.fromEntries(['terrain-style', 'relief-scale', 'layer-contours', 'animate-effects', 'time-slider']
      .map((id) => { const e = document.getElementById(id); return [id, e.type === 'checkbox' ? e.checked : e.value]; })));

    // Untouched: it opens on the view it will keep, and ends as the same page with everything read at once.
    const untouched = await open();
    assert.equal(await untouched.evaluate(() => !!PandionViewer.views[0].renderer.terrain.isLandscape), false);
    assert.equal(await untouched.locator('#surroundings-status').textContent(), 'Loading the landscape…');
    assert.deepEqual(await untouched.evaluate(() => landscapeDraws), []);
    const opening = await view(untouched);
    release(); await arrived(untouched); await settle(untouched, 3);
    assert.deepEqual(await untouched.evaluate(() => landscapeDraws), ['landscape']);
    // Only the height may differ: the real ground under the camera lifts it where it would be too low.
    const ends = await view(untouched), level = (v) => v.at.filter((_, i) => i !== 1);
    assert.deepEqual(level(ends), level(opening));
    assert.ok(ends.at[1] >= opening.at[1]);
    assert.equal((await controls(untouched))['terrain-style'], 'imagery');
    await untouched.locator('#camera-reset').click(); await settle(untouched, 3);
    assert.deepEqual(await view(untouched), ends);
    await untouched.close();

    const slow = await open();
    await slow.waitForFunction(() => landscapeDraws.includes('preview'));
    assert.match(await slow.locator('#surroundings-status').textContent(), /^Terrain preview/);
    release(); await arrived(slow); await settle(slow, 3);
    assert.deepEqual(await slow.evaluate(() => landscapeDraws), ['preview', 'landscape']);
    await slow.close();

    const playing = await open();
    await playing.evaluate(() => document.getElementById('btn-play').click());
    await settle(playing, 1);
    assert.deepEqual(await playing.evaluate(() => landscapeDraws), ['preview']);
    release(); await arrived(playing);
    await playing.close();

    // Chosen by the reader before they arrive: style, relief, contours, effects, camera, time and playback stay.
    const chosen = await open();
    await chosen.locator('#legend summary').click();
    await chosen.selectOption('#terrain-style', 'elevation'); await chosen.selectOption('#relief-scale', '2');
    await chosen.locator('#layer-contours').check(); await chosen.locator('#animate-effects').uncheck();
    await chosen.locator('#zoom-in').click(); await settle(chosen, 3);
    await chosen.locator('#time-slider').fill('30');
    await chosen.selectOption('#speed-select', '5'); await chosen.locator('#btn-play').click();
    const held = {view: await view(chosen), controls: await controls(chosen)};
    release(); await arrived(chosen); await settle(chosen, 3);
    assert.equal(await chosen.locator('#btn-play').getAttribute('aria-label'), 'Pause');
    await chosen.locator('#btn-play').click();
    const after = await controls(chosen);
    assert.ok(Number(after['time-slider']) >= Number(held.controls['time-slider']));
    assert.deepEqual({...after, 'time-slider': 0}, {...held.controls, 'time-slider': 0});
    assert.deepEqual(await view(chosen), held.view);

    const above = await open();
    await above.locator('#view-2d').click(); await above.locator('#zoom-in').click(); await settle(above, 3);
    const top = await view(above);
    release(); await arrived(above); await settle(above, 3);
    const over = (v) => ({...v, at: v.at.filter((_, i) => i !== 1)});   // the height of a top view does not show
    assert.deepEqual(over(await view(above)), over(top));
    assert.equal(top.mode, '2d');

    // Arriving while another view of the page is open changes nothing there; the map opens as usual afterwards.
    const elsewhere = await open();
    await elsewhere.locator('.nav-link[href="#datos"]').click();
    release(); await elsewhere.waitForFunction(() => !document.getElementById('surroundings-status'));
    assert.equal(await elsewhere.locator('#datos').isVisible(), true);
    await elsewhere.locator('.nav-link[href="#comparacion"]').click(); await settle(elsewhere, 3);
    assert.deepEqual(await elsewhere.evaluate(() => PandionViewer.views.map((v) => v.renderer.terrain.isLandscape)), [true, true]);
    const opens = await view(elsewhere);
    await elsewhere.locator('#camera-reset').click(); await settle(elsewhere, 3);
    assert.deepEqual(await view(elsewhere), opens);

    // A page cut off in the middle of them stays usable and says so.
    const half = path.join(directory, 'half.html');
    fs.writeFileSync(half, html.subarray(0, cut + Math.floor((html.length - cut) / 2)));
    const partial = await browser.newPage({viewport: {width: 800, height: 520}});
    await quietLoop(partial);
    partial.on('pageerror', (e) => errors.push(String(e)));
    await partial.goto(pathToFileURL(half).href);
    await partial.waitForFunction(() => /did not load/.test(document.getElementById('surroundings-status')?.textContent));
    await partial.locator('#time-slider').fill('60');
    assert.equal(await partial.evaluate(() => PandionViewer.now), 60);
    const broken = path.join(directory, 'broken.html');
    const brokenTail = html.subarray(cut).toString().replace(/data:image\/jpeg;base64,[^"]+/, 'data:image/jpeg;base64,invalid');
    fs.writeFileSync(broken, Buffer.concat([html.subarray(0, cut), Buffer.from(brokenTail)]));
    await partial.goto(pathToFileURL(broken).href);
    await partial.waitForFunction(() => /did not load/.test(document.getElementById('surroundings-status')?.textContent));
    assert.equal(await partial.evaluate(() => !!PandionViewer.views[0].renderer.terrain.isLandscape), false);
    assert.deepEqual(errors, []);
    console.log('Landscape checks: real ground, exact cells, flames, relief, picking, aircraft view, north-up top view, scenario switching, comparison, reduced motion, late and missing surroundings: OK');
  } finally {
    if (browser) await browser.close();
    server?.close(); server?.closeAllConnections();
    fs.rmSync(directory, {recursive: true, force: true});
  }
})().catch((error) => { console.error(error); process.exitCode = 1; });
