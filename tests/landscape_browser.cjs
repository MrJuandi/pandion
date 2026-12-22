// Browser checks for replays drawn inside their real surroundings (pandion.landscape).
const {chromium} = require('playwright');
const {execFileSync} = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const assert = require('node:assert/strict');

const fixture = `
import sys
from pathlib import Path
sys.path.insert(0, 'tests')
from test_landscape import replay, write_landscape
from pandion.viewer import build_viewer_html
folder = Path(sys.argv[1])
write_landscape(folder / 'x')
arrival = [[None] * 5 for _ in range(5)]
arrival[2][2], arrival[2][3], arrival[3][2] = 0.0, 20.0, 40.0
track = [dict(time_s=0, position_m=[250, 250], aircraft_index=0), dict(time_s=60, position_m=[4500, 250], aircraft_index=0),
         dict(time_s=120, position_m=[250, 250], aircraft_index=0)]
land = replay(arrival_time_s=arrival, aircraft_track=track, aircraft_initial_state=[dict(index=0, position_m=[250, 250], water_l=6137, capacity_l=6137)],
              drops=[dict(time_s=50, aircraft_index=0, water_l=6137, position_m=[450, 450], treated_cells=[[4, 4]])],
              decisions=[dict(time_s=50, aircraft_index=0, aircraft_water_l=0, order=dict(type='DROP', target_m=[450, 450]))])
plain = replay(scenario_id='plain', origin_m=[0, 0], arrival_time_s=arrival)
(folder / 'index.html').write_text(build_viewer_html([land, {**land, 'policy': 'ppo'}, plain], landscape_dirs=[folder / 'x']), encoding='utf-8')
`;
// Advance the camera without drawing every step: software rendering of a landscape is slow.
const settle = (page, frames = 90) => page.evaluate((n) => {
  for (const {renderer} of PandionViewer.views) {
    const gl = renderer.renderer, draw = gl.render;
    gl.render = () => {};
    try { for (let i = 0; i < n; i++) renderer.frame(performance.now() + i * 16); } finally { gl.render = draw; }
    renderer.frame(performance.now()); gl.getContext().finish();
  }
}, frames);

(async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'pandion-landscape-'));
  let browser;
  try {
    execFileSync(process.env.PANDION_PYTHON || 'python3', ['-c', fixture, directory], {cwd: path.resolve(__dirname, '..')});
    browser = await chromium.launch({headless: true, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
      ...(process.env.PANDION_CHROMIUM_EXECUTABLE ? {executablePath: process.env.PANDION_CHROMIUM_EXECUTABLE} : {})});
    const page = await browser.newPage({viewport: {width: 800, height: 520}});
    const errors = [];
    page.on('pageerror', (e) => errors.push(String(e)));
    page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
    await page.goto(pathToFileURL(path.join(directory, 'index.html')).href);
    const scene = (body, argument) => page.evaluate(`(() => { const r = PandionViewer.views[0].renderer, a = ${JSON.stringify(argument ?? null)}; return (${body}); })()`);
    const slider = page.locator('#time-slider');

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
    assert.deepEqual(await page.evaluate(() => PandionViewer.views.map((v) => v.renderer.terrain.isLandscape)), [true, true]);
    await page.emulateMedia({reducedMotion: 'reduce'}); await settle(page, 5);
    assert.equal(await page.evaluate(() => { const r = PandionViewer.views[0].renderer; r.frame(1000); const a = r.canvas.toDataURL(); r.frame(9000); return a === r.canvas.toDataURL(); }), true);
    assert.deepEqual(errors, []);
    console.log('Landscape checks: real ground, exact cells, flames, relief, picking, aircraft view, north-up top view, scenario switching, comparison, reduced motion: OK');
  } finally {
    if (browser) await browser.close();
    fs.rmSync(directory, {recursive: true, force: true});
  }
})().catch((error) => { console.error(error); process.exitCode = 1; });
