// Browser regression tests for 3D scene and 2D compatibility map defects.
const {launch, quietLoop, settle, NO_WEBGL} = require('./browser_helpers.cjs');
const {execFileSync} = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const assert = require('node:assert/strict');


(async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'pandion-scene-'));
  const target = path.join(directory, 'index.html');
  const fixture = `
import math, sys
from pathlib import Path
from pandion.viewer import write_viewer_html

step = 100.0 * math.tan(math.radians(30.0))
pyramid = [[round(1000.0 - max(abs(r - 2), abs(c - 2)) * step, 4) for c in range(5)] for r in range(5)]
flat_fuel = [[101] * 5 for _ in range(5)]
water = [[False] * 5 for _ in range(5)]
water[2][2] = True
arrival = [[None] * 5 for _ in range(5)]
arrival[2][2] = 0.0
arrival[2][3] = 20.0
arrival[3][2] = 40.0

base = dict(
    scenario_id='scene-test', policy='ppo', horizon_s=180,
    grid=dict(rows=5, cols=5, cell_size_m=100), origin_m=[300000, 4600000], crs='EPSG:25831',
    arrival_time_s=arrival, fuel_grid=flat_fuel, water_mask=water, elevation_m=pyramid,
    affected_area_ha=3.0, aircraft_metrics=dict(total_water_dropped_l=6137, total_flight_distance_km=2.0, rejected_orders=0),
    aircraft_initial_state=[dict(index=0, position_m=[150, 150], water_l=6137, capacity_l=6137)],
    aircraft_track=[dict(time_s=0, position_m=[50, 50], aircraft_index=0),
                    dict(time_s=60, position_m=[250, 250], aircraft_index=0),
                    dict(time_s=120, position_m=[450, 450], aircraft_index=0)],
    decisions=[dict(time_s=20, aircraft_index=0, aircraft_water_l=0, order=dict(type='DROP', target_m=[100, 100]))],
    drops=[dict(time_s=20, aircraft_index=0, water_l=6137, position_m=[100, 100], treated_cells=[[1, 1]])],
)

# Policy 1: exact same drop count (1) and time (20), different position [400, 400].
alt_drops = {
    **base, 'policy': 'heuristic',
    'decisions': [dict(time_s=20, aircraft_index=0, aircraft_water_l=0, order=dict(type='DROP', target_m=[400, 400]))],
    'drops': [dict(time_s=20, aircraft_index=0, water_l=6137, position_m=[400, 400], treated_cells=[[4, 4]])],
}

# Scenario 2: two aircraft dropping 10 s apart with orthogonal headings.
curtains = {
    **base, 'scenario_id': 'curtains',
    'aircraft_initial_state': [
        dict(index=0, position_m=[50, 150], water_l=6137, capacity_l=6137),
        dict(index=1, position_m=[450, 50], water_l=6137, capacity_l=6137),
    ],
    'aircraft_track': [
        dict(time_s=0, position_m=[50, 150], aircraft_index=0),
        dict(time_s=60, position_m=[250, 150], aircraft_index=0),   # heading East [1, 0]
        dict(time_s=0, position_m=[450, 50], aircraft_index=1),
        dict(time_s=60, position_m=[450, 450], aircraft_index=1),  # heading North [0, 1]
    ],
    'decisions': [
        dict(time_s=20, aircraft_index=0, aircraft_water_l=0, order=dict(type='DROP', target_m=[100, 150])),
        dict(time_s=30, aircraft_index=1, aircraft_water_l=0, order=dict(type='DROP', target_m=[450, 250])),
    ],
    'drops': [
        dict(time_s=20, aircraft_index=0, water_l=6137, position_m=[100, 150], treated_cells=[[1, 1]]),
        dict(time_s=30, aircraft_index=1, water_l=6137, position_m=[450, 250], treated_cells=[[2, 4]]),
    ],
}

# Scenario 3: distinct 4x4 terrain; aircraft leaves the 400 m x 400 m grid far to the east, then returns.
outside = {
    **base, 'scenario_id': 'outside',
    'grid': dict(rows=4, cols=4, cell_size_m=100),
    'arrival_time_s': [[0.0 if (r, c) == (1, 1) else None for c in range(4)] for r in range(4)],
    'fuel_grid': [[101] * 4 for _ in range(4)],
    'water_mask': [[r == 1 and c == 1 for c in range(4)] for r in range(4)],
    'elevation_m': [[round(800.0 - max(abs(r - 1.5), abs(c - 1.5)) * step, 4) for c in range(4)] for r in range(4)],
    'aircraft_initial_state': [dict(index=0, position_m=[200, 200], water_l=6137, capacity_l=6137)],
    'aircraft_track': [
        dict(time_s=0, position_m=[200, 200], aircraft_index=0),
        dict(time_s=60, position_m=[4500, 200], aircraft_index=0),
        dict(time_s=120, position_m=[200, 200], aircraft_index=0),
    ],
    'decisions': [dict(time_s=20, aircraft_index=0, aircraft_water_l=0, order=dict(type='DROP', target_m=[200, 200]))],
    'drops': [dict(time_s=20, aircraft_index=0, water_l=6137, position_m=[200, 200], treated_cells=[[1, 1]])],
}

write_viewer_html([base, alt_drops, curtains, outside], Path(sys.argv[1]))
`;
  execFileSync(process.env.PANDION_PYTHON || 'python3', ['-c', fixture, target], {cwd: path.resolve(__dirname, '..')});


  let browser;
  try {
    browser = await launch();
    const context = await browser.newContext({viewport: {width: 1280, height: 860}, reducedMotion: 'no-preference'});
    const page = await context.newPage();
    await quietLoop(page);
    const errors = [];
    page.on('pageerror', e => errors.push(String(e)));
    await page.goto(pathToFileURL(target).href);

    const slider = page.locator('#time-slider');
    await page.locator('#legend summary').click();   // layers and relief start folded

    // 1. Switching replays with identical drop counts must update drop ring positions.
    await slider.fill('60');
    await settle(page, 5);
    const ringPos0 = await page.evaluate(() => PandionViewer.views[0].renderer.dropGroup.children[0].position.toArray());
    await page.selectOption('#policy-select', '1');
    await settle(page, 5);
    const ringPos1 = await page.evaluate(() => PandionViewer.views[0].renderer.dropGroup.children[0].position.toArray());
    assert.notDeepEqual(ringPos0.map(Math.round), ringPos1.map(Math.round), 'Defect 1: drop ring stayed from previous replay');

    // 2. Changing relief exaggeration must update marker heights.
    await page.selectOption('#policy-select', '0');
    await page.selectOption('#relief-scale', '1');
    await settle(page, 3);
    const markers1 = await page.evaluate(() => PandionViewer.views[0].renderer.markerGroup.children.map(c => c.position.y));
    assert.ok(markers1.length >= 2, 'Expected water marker pole and label');
    await page.selectOption('#relief-scale', '3');
    await settle(page, 3);
    const markers3 = await page.evaluate(() => PandionViewer.views[0].renderer.markerGroup.children.map(c => c.position.y));
    assert.ok(markers3[0] > markers1[0] + 100, `Defect 2: marker height did not scale with relief (${markers1[0]} -> ${markers3[0]})`);
    await page.selectOption('#relief-scale', '1.5');

    // 3. Repeated replay switching and scrubbing must keep GPU geometries and textures bounded.
    for (const rel of ['1', '2']) {
      await page.selectOption('#relief-scale', rel);
      for (let k = 0; k < 2; k++) {
        await page.selectOption('#policy-select', String(k));
        await slider.fill('0'); await slider.fill('60');
        await settle(page, 2, true);
      }
    }
    const memWarm = await page.evaluate(() => {
      const m = PandionViewer.views[0].renderer.renderer.info.memory;
      return {geometries: m.geometries, textures: m.textures};
    });
    for (let i = 0; i < 12; i++) {
      await page.selectOption('#policy-select', String(i % 2));
      await slider.fill(String((i % 3) * 30));
      await page.selectOption('#relief-scale', i % 2 ? '1' : '2');
      await settle(page, 2, true);
    }
    const memAfter = await page.evaluate(() => {
      const m = PandionViewer.views[0].renderer.renderer.info.memory;
      return {geometries: m.geometries, textures: m.textures};
    });
    assert.equal(memAfter.geometries, memWarm.geometries, `Defect 3: geometries leaked (${memWarm.geometries} -> ${memAfter.geometries})`);
    assert.equal(memAfter.textures, memWarm.textures, `Defect 3: textures leaked (${memWarm.textures} -> ${memAfter.textures})`);
    // Also verify dispose() frees geometries and textures on an instance.
    const disposedMem = await page.evaluate(() => {
      const host = document.createElement('div');
      host.style.width = '300px'; host.style.height = '200px';
      document.body.append(host);
      const s = new window.PandionScene3D(host);
      const r = PandionViewer.views[0].replay;
      s.setReplay(r, 1.5);
      s.setState({now: 60, mode: 'combined', style: 'fuel', layers: {front: true, burn: true, reports: false, drops: true, track: true, contours: true, labels: true, grid: false, smoke: false}, allDrops: r.drops, drops: r.drops, refills: [[150, 150]], waterLabel: [250, 250], fleet: [{index: 0, position: [250, 250], heading: [1, 0], trail: [[50, 50], [250, 250]], labelLines: ['PN-01', 'Standby'], accent: '#7dd3fc'}]}, window.PandionFire.fireState(r, 60));
      s.frame(100);
      const before = {...s.renderer.info.memory};
      s.dispose();
      const after = {...s.renderer.info.memory};
      host.remove();
      return {before, after};
    });
    assert.ok(disposedMem.before.geometries > 20 && disposedMem.before.textures > 0);
    assert.ok(disposedMem.after.geometries <= 2, `Defect 3: dispose() left geometries (${disposedMem.after.geometries})`);
    assert.equal(disposedMem.after.textures, 0, `Defect 3: dispose() left textures (${disposedMem.after.textures})`);
    await page.selectOption('#relief-scale', '1.5');

    // 4. Two drops 10 s apart by two aircraft must draw two water curtains with own headings.
    await page.selectOption('#scenario-select', 'curtains');
    await slider.fill('32');
    await settle(page, 4);
    const curtainStats = await page.evaluate(() => {
      const r = PandionViewer.views[0].renderer;
      const g = r.water.geometry;
      const count = g.drawRange.count === Infinity ? g.attributes.position.count : g.drawRange.count;
      const pos = g.attributes.position;
      const w0 = r.world(100, 150), w1 = r.world(450, 250);
      let near0 = 0, near1 = 0;
      const xs1 = [], zs1 = [];
      for (let i = 0; i < count; i++) {
        const x = pos.getX(i), z = pos.getZ(i);
        if (Math.hypot(x - w0.x, z - w0.z) < r.symbol * 3) near0++;
        if (Math.hypot(x - w1.x, z - w1.z) < r.symbol * 3) { near1++; xs1.push(x); zs1.push(z); }
      }
      const spanX1 = xs1.length ? Math.max(...xs1) - Math.min(...xs1) : 0;
      const spanZ1 = zs1.length ? Math.max(...zs1) - Math.min(...zs1) : 0;
      return {visible: r.water.visible, near0, near1, spanX1, spanZ1};
    });
    assert.equal(curtainStats.visible, true);
    assert.ok(curtainStats.near0 > 20, `Defect 4: missing first water curtain (${curtainStats.near0})`);
    assert.ok(curtainStats.near1 > 20, `Defect 4: missing second water curtain (${curtainStats.near1})`);
    assert.ok(curtainStats.spanZ1 > curtainStats.spanX1, `Defect 4: second curtain did not use aircraft 1 North heading (spanX=${curtainStats.spanX1}, spanZ=${curtainStats.spanZ1})`);

    // 5. Baked hillshade lit from NW (315 deg, 45 deg alt) on 30-degree planar slopes.
    await page.selectOption('#scenario-select', 'scene-test');
    const shades = await page.evaluate(() => {
      const p = PandionViewer.views[0].renderer.painter;
      return {north: p.shade(3, 2), south: p.shade(1, 2), west: p.shade(2, 1), east: p.shade(2, 3)};
    });
    assert.ok(shades.north > shades.south, `Defect 5: north slope (${shades.north}) must be brighter than south (${shades.south})`);
    assert.ok(shades.west > shades.east, `Defect 5: west slope (${shades.west}) must be brighter than east (${shades.east})`);

    // 6. Exaggeration change keeps chase mode and 3D camera viewpoint; terrain change notifies onModeChange.
    await page.locator('#cam-chase').click();
    await settle(page, 10);
    assert.equal(await page.evaluate(() => PandionViewer.cameraMode), 'chase');
    await page.selectOption('#relief-scale', '3');
    await settle(page, 5);
    assert.equal(await page.evaluate(() => PandionViewer.cameraMode), 'chase', 'Defect 6: viewer cameraMode left chase');
    assert.equal(await page.evaluate(() => PandionViewer.views[0].renderer.mode), 'chase', 'Defect 6: renderer.mode left chase');
    assert.equal(await page.locator('#cam-chase').getAttribute('aria-pressed'), 'true');
    // Verify 3D custom viewpoint XZ preserved across relief change.
    await page.locator('#view-3d').click();
    await settle(page, 10);
    await page.evaluate(() => PandionViewer.views[0].renderer.panBy(0.25, 0.15));
    const camBeforeRelief = await page.evaluate(() => {
      const s = PandionViewer.views[0].renderer.cameraState();
      return {px: s.position.x, pz: s.position.z, tx: s.target.x, tz: s.target.z};
    });
    await page.selectOption('#relief-scale', '1');
    await settle(page, 5);
    const camAfterRelief = await page.evaluate(() => {
      const s = PandionViewer.views[0].renderer.cameraState();
      return {px: s.position.x, pz: s.position.z, tx: s.target.x, tz: s.target.z};
    });
    assert.ok(Math.hypot(camAfterRelief.px - camBeforeRelief.px, camAfterRelief.pz - camBeforeRelief.pz) < 1e-3, 'Defect 6: 3D camera XZ moved on relief change');
    assert.ok(Math.hypot(camAfterRelief.tx - camBeforeRelief.tx, camAfterRelief.tz - camBeforeRelief.tz) < 1e-3, 'Defect 6: 3D target XZ moved on relief change');
    // Verify scenario switch from chase resets mode to 3d and fires onModeChange.
    await page.locator('#cam-chase').click();
    await page.selectOption('#scenario-select', 'outside');
    assert.equal(await page.evaluate(() => PandionViewer.cameraMode), '3d', 'Defect 6: scenario switch did not notify onModeChange');
    assert.equal(await page.locator('#cam-chase').getAttribute('aria-pressed'), 'false');

    // 7. Chase when aircraft leaves the grid: chaseOutside true, terrain/edge stays in view, resumes on return.
    await slider.fill('0');
    await page.locator('#cam-chase').click();
    await settle(page, 30);
    const chaseInside = await page.evaluate(() => {
      const r = PandionViewer.views[0].renderer;
      const desc = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(r), 'chaseOutside');
      return {outside: r.chaseOutside, readOnly: !!desc && typeof desc.get === 'function' && desc.set === undefined};
    });
    assert.equal(chaseInside.readOnly, true, 'Defect 7: chaseOutside must be a read-only getter');
    assert.equal(chaseInside.outside, false);
    await slider.fill('60');
    await settle(page, 120);
    const chaseOut = await page.evaluate(() => {
      const r = PandionViewer.views[0].renderer;
      r.camera.updateMatrixWorld();
      const center = new window.THREE.Vector3(0, r.relief * 0.28, 0).project(r.camera);
      const edge = new window.THREE.Vector3(r.W / 2, r.heightAt(r.W, r.H / 2) ?? 0, 0).project(r.camera);
      const inView = (v) => v.z >= -1 && v.z <= 1 && Math.abs(v.x) <= 1 && Math.abs(v.y) <= 1;
      return {outside: r.chaseOutside, mode: r.mode, centerIn: inView(center), edgeIn: inView(edge), center: center.toArray(), edge: edge.toArray()};
    });
    assert.equal(chaseOut.outside, true, 'Defect 7: chaseOutside must be true outside grid');
    await page.waitForFunction(() => !document.getElementById('off-map').hidden);
    await page.evaluate(() => { document.getElementById('camera-hint').hidden = false; });
    assert.equal(await page.locator('#camera-hint').isVisible(), false, 'controls hint overlaps the off-map notice');
    assert.equal(chaseOut.mode, 'chase');
    assert.ok(chaseOut.centerIn || chaseOut.edgeIn, `Defect 7: neither terrain center nor nearest edge in view (${JSON.stringify(chaseOut)})`);
    await slider.fill('120');
    await settle(page, 120);
    assert.equal(await page.evaluate(() => PandionViewer.views[0].renderer.chaseOutside), false, 'Defect 7: chaseOutside must reset when returning');
    await page.locator('#view-3d').click();

    // One zoom click moves every comparison panel exactly once.
    await page.selectOption('#scenario-select', 'scene-test');
    await page.locator('.nav-link[href="#comparacion"]').click();
    await settle(page, 90);
    const distances = () => page.evaluate(() => PandionViewer.views.map(v => {
      const s = v.renderer.cameraState(); return s.position.distanceTo(s.target);
    }));
    const farther = await distances();
    await page.locator('#zoom-in').click();
    const closer = await distances();
    assert.ok(farther.length >= 2);
    farther.forEach((d, i) => assert.ok(Math.abs(d / closer[i] - 1.25) < 0.01, `zoom applied more than once (panel ${i}: ${d / closer[i]})`));
    await page.locator('.nav-link[href="#mapa"]').click();

    // 9. prefers-reduced-motion: freeze smoke, flicker, rotors, immediate transitions, keep water/playback.
    await page.selectOption('#scenario-select', 'scene-test');
    await slider.fill('25');
    await page.emulateMedia({reducedMotion: 'reduce'});
    await settle(page, 5);
    const rmFrames = await page.evaluate(() => {
      const r = PandionViewer.views[0].renderer;
      r.frame(1000);
      const a = r.canvas.toDataURL();
      r.frame(5000);
      const b = r.canvas.toDataURL();
      const beforeFront = r.cameraState().position.toArray();
      r.setCameraMode('front');
      const immediateFront = r.cameraState().position.toArray();
      r.frame(5100);
      const settledFront = r.cameraState().position.toArray();
      return {same: a === b, immediate: JSON.stringify(immediateFront.map(Math.round)) === JSON.stringify(settledFront.map(Math.round)), moved: JSON.stringify(beforeFront.map(Math.round)) !== JSON.stringify(immediateFront.map(Math.round))};
    });
    assert.equal(rmFrames.same, true, 'Defect 9: paused reduced-motion frames must produce identical pixels');
    assert.equal(rmFrames.moved, true, 'Defect 9: setCameraMode("front") did not move camera');
    assert.equal(rmFrames.immediate, true, 'Defect 9: camera transition was not immediate under reduced motion');
    // Water curtain and simulation playback still update under reduced motion.
    const beforeAdvance = await page.evaluate(() => {
      const r = PandionViewer.views[0].renderer; r.frame(6000); return r.canvas.toDataURL();
    });
    await slider.fill('35');
    const afterAdvance = await page.evaluate(() => {
      const r = PandionViewer.views[0].renderer; r.frame(6100); return {png: r.canvas.toDataURL(), waterVisible: r.water.visible};
    });
    assert.equal(afterAdvance.waterVisible, true, 'Defect 9: water curtain must still show under reduced motion');
    assert.notEqual(beforeAdvance, afterAdvance.png, 'Defect 9: simulation time advance must still update scene');
    await page.emulateMedia({reducedMotion: 'no-preference'});
    // "Animate effects" stops flames, smoke and rotors for readers who did not ask their system for less motion.
    const still = () => page.evaluate(() => { const r = PandionViewer.views[0].renderer; r.frame(20000); const a = r.canvas.toDataURL(); r.frame(24000); return a === r.canvas.toDataURL(); });
    assert.equal(await still(), false);
    await page.evaluate(() => { document.getElementById('legend').open = true; });
    await page.locator('#animate-effects').uncheck();
    assert.equal(await still(), true, 'Effects keep moving after "Animate effects" is off');
    await page.locator('#animate-effects').check();
    await page.evaluate(() => { document.getElementById('legend').open = false; });
    await page.locator('#view-3d').click();
    await settle(page, 10);

    assert.deepEqual(errors, []);

    // 8. No-WebGL PandionFlatMap: pointer drag, wheel zoom around cursor, dblclick focusAt, and comparison sync.
    const flatBrowser = await launch(NO_WEBGL);
    try {
      const flatPage = await flatBrowser.newPage({viewport: {width: 1280, height: 860}});
      await quietLoop(flatPage);
      const flatErrors = [];
      flatPage.on('pageerror', e => flatErrors.push(String(e)));
      await flatPage.goto(pathToFileURL(target).href);
      const canvas = flatPage.locator('#map-canvas');
      assert.equal(await canvas.getAttribute('data-renderer'), 'canvas-fallback');
      const box = await canvas.boundingBox();

      // Pointer drag to pan.
      const s0 = await flatPage.evaluate(() => PandionViewer.views[0].renderer.cameraState());
      await flatPage.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5);
      await flatPage.mouse.down();
      await flatPage.mouse.move(box.x + box.width * 0.5 + 120, box.y + box.height * 0.5 + 80, {steps: 5});
      await flatPage.mouse.up();
      const s1 = await flatPage.evaluate(() => PandionViewer.views[0].renderer.cameraState());
      assert.ok(s1.pan[0] > s0.pan[0] + 0.05 && s1.pan[1] > s0.pan[1] + 0.05, `Defect 8: drag did not pan (${JSON.stringify(s0)} -> ${JSON.stringify(s1)})`);

      // Wheel zoom about cursor keeps cell under cursor steady.
      await flatPage.locator('#camera-reset').click();
      const wx = box.x + box.width * 0.6, wy = box.y + box.height * 0.35;
      await flatPage.mouse.move(wx, wy);
      const pickBefore = await flatPage.evaluate(([x, y]) => PandionViewer.views[0].renderer.pick(x, y), [wx, wy]);
      assert.ok(pickBefore, 'Expected valid cell under cursor before wheel');
      await flatPage.mouse.wheel(0, -300);
      const zAfter = await flatPage.evaluate(() => PandionViewer.views[0].renderer.cameraState().zoom);
      const pickAfter = await flatPage.evaluate(([x, y]) => PandionViewer.views[0].renderer.pick(x, y), [wx, wy]);
      assert.ok(zAfter > 1.1, `Defect 8: wheel did not zoom (${zAfter})`);
      assert.deepEqual(pickAfter, pickBefore, 'Defect 8: wheel zoom did not stay centered on cursor');

      // Double click centers clicked cell via focusAt.
      await flatPage.locator('#camera-reset').click();
      const fx = box.x + box.width * 0.62, fy = box.y + box.height * 0.38;
      const targetCell = await flatPage.evaluate(([x, y]) => PandionViewer.views[0].renderer.pick(x, y), [fx, fy]);
      assert.ok(targetCell, 'Expected valid cell at dblclick target');
      await flatPage.mouse.dblclick(fx, fy);
      const centerCell = await flatPage.evaluate(([cx, cy]) => PandionViewer.views[0].renderer.pick(cx, cy), [box.x + box.width / 2, box.y + box.height / 2]);
      assert.deepEqual(centerCell, targetCell, 'Defect 8: dblclick did not center clicked point');

      // Comparison panels sync on flat map mouse interactions.
      await flatPage.locator('.nav-link[href="#comparacion"]').click();
      const cbox = await flatPage.locator('#map-canvas').boundingBox();
      await flatPage.mouse.move(cbox.x + cbox.width / 2, cbox.y + cbox.height / 2);
      await flatPage.mouse.down();
      await flatPage.mouse.move(cbox.x + cbox.width / 2 + 60, cbox.y + cbox.height / 2 + 30, {steps: 4});
      await flatPage.mouse.up();
      await flatPage.mouse.wheel(0, -180);
      const synced = await flatPage.evaluate(() => ({
        a: PandionViewer.views[0].renderer.cameraState(),
        b: PandionViewer.views[1].renderer.cameraState(),
      }));
      assert.deepEqual(synced.a, synced.b, 'Defect 8: comparison panels out of sync on flat map');
      await flatPage.locator('#zoom-in').click();
      const zoomed = await flatPage.evaluate(() => PandionViewer.views.map(v => v.renderer.cameraState().zoom));
      zoomed.forEach(z => assert.ok(Math.abs(z / synced.a.zoom - 1.25) < 0.01, `flat zoom applied more than once (${z / synced.a.zoom})`));
      assert.deepEqual(flatErrors, []);
    } finally { await flatBrowser.close(); }

    console.log('Scene regression checks (defects 1-9): OK');
  } finally {
    if (browser) await browser.close();
    fs.rmSync(directory, {recursive: true, force: true});
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
