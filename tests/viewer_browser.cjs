// Optional browser regression check: requires Node, Playwright and Chromium.
const {launch, quietLoop, settle, NO_WEBGL} = require('./browser_helpers.cjs');
const {execFileSync} = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const assert = require('node:assert/strict');
const Fleet = require('../pandion/viewer_assets/fleet.js');

// A refill service waypoint must keep positionAt fixed at the water source.
assert.deepEqual(Fleet.positionAt([
  {t: 0, p: [0, 0]}, {t: 60, p: [600, 0]}, {t: 240, p: [600, 0]},
], 150), [600, 0]);
const refillReplay = {aircraft_initial_state: [{index: 0, position_m: [0, 0], water_l: 0, capacity_l: 6137}],
  aircraft_track: [{time_s: 0, position_m: [0, 0]}, {time_s: 60, position_m: [600, 0]}, {time_s: 100, position_m: [600, 0]}],
  decisions: [{time_s: 240, decision_time_s: 0, completed_at_s: 240, aircraft_water_l: 6137,
    order: {type: 'RETURN_TO_REFILL'}}]};
const refillAtHorizon = Fleet.at(Fleet.derive(refillReplay)[0], 100);
assert.equal(refillAtHorizon.water, 0);
assert.equal(refillAtHorizon.phase, 'Heading to refill / refilling');

const camera = (page, index = 0) => page.evaluate(i => {
  const s = PandionViewer.views[i].renderer.cameraState();
  return {ortho: s.ortho, position: s.position ? s.position.toArray().map(n => Math.round(n)) : null, target: s.target ? s.target.toArray().map(n => Math.round(n)) : null};
}, index);

(async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'pandion-viewer-'));
  const target = path.join(directory, 'index.html');
  const fixture = `
import sys
from pathlib import Path
from pandion.viewer import write_viewer_html
base = dict(scenario_id='rectangular', policy='PPO de prueba', horizon_s=180,
    grid=dict(rows=2, cols=3, cell_size_m=100), origin_m=[300000,4600000], crs='EPSG:25831',
    arrival_time_s=[[0,None,120],[None,60,None]], fuel_grid=[[101,145,186],[0,101,145]],
    water_mask=[[False,False,False],[True,False,False]], elevation_m=[[300,310,320],[320,330,340]],
    environment=dict(schema_version='nightjar-environment-0.1',weather_mode='station_intervals',time_origin_utc='2025-08-15T12:00:00Z',
        terrain=dict(source=dict(provider='Copernicus',dataset='DEM 30 m')),
        station=dict(code='WX-1',name='Estación de prueba'),sources=['AEMET'],assumptions=['Humedad estimada'],
        forcing=[
            dict(start_s=0,end_s=60,available_at_s=60,midflame_wind_to_m_s=[3,4],moisture=dict(dead_1h=0.08),
                station_weather=dict(air_temperature_c=24,relative_humidity_pct=42,precipitation_mm=0.2,wind_speed_2m_m_s=5,wind_from_deg=180),
                interval_start_utc='2025-08-15T12:00:00Z',interval_end_utc='2025-08-15T12:01:00Z'),
            dict(start_s=60,end_s=180,available_at_s=180,midflame_wind_to_m_s=[0,8],moisture=dict(dead_1h=0.12),
                station_weather=dict(air_temperature_c=27,relative_humidity_pct=35,precipitation_mm=1.5,wind_speed_2m_m_s=9,wind_from_deg=270),
                interval_start_utc='2025-08-15T12:01:00Z',interval_end_utc='2025-08-15T12:03:00Z')]),
    affected_area_ha=3, aircraft_metrics=dict(total_water_dropped_l=6137,total_flight_distance_km=1.5,rejected_orders=0),
    aircraft_track=[dict(time_s=0,position_m=[50,50]),dict(time_s=90,position_m=[200,100]),dict(time_s=150,position_m=[250,150])],
    decisions=[
        dict(time_s=0, aircraft_water_l=6137, observation=dict(aircraft=dict(position_m=[50,50]),fire_reports=[[0,0]],environment_weather=None),order=dict(type='HOLD')),
        dict(time_s=60, aircraft_water_l=6137, observation=dict(aircraft=dict(position_m=[50,50]),fire_reports=[[0,0]],
            environment_weather=dict(available_at_s=60,midflame_wind_to_m_s=[3,4],moisture=dict(dead_1h=0.08),
                station_weather=dict(air_temperature_c=24,relative_humidity_pct=42,precipitation_mm=0.2))),order=dict(type='HOLD')),
        dict(time_s=150, aircraft_water_l=0, observation=dict(aircraft=dict(position_m=[200,100]),fire_reports=[[0,0],[1,1]]), order=dict(type='DROP',target_m=[200,100]))],
    drops=[dict(time_s=90,position_m=[200,100],newly_blocked_cells=[[1,2]])])
long = {**base,'policy':'Heurística de prueba','horizon_s':600,'environment':dict(schema_version='nightjar-environment-0.1',weather_mode='constant_synthetic',time_origin_utc='2025-08-15T12:00:00Z',terrain=dict(source=''),forcing=[]),'metadata':dict(wind_to_m_s=[2,0],terrain=dict(label='Relieve plano',source='',display_only=False))}
static = {**base,'scenario_id':'static','policy':'Cartografía · sin episodio','horizon_s':0,'affected_area_ha':None,'decisions':[],'drops':[],'aircraft_track':[],'environment':None}
high = {**base,'scenario_id':'high','elevation_m':[[1300,1310,1320],[1320,1330,1340]]}
third = {**base,'policy':'Tercera política','horizon_s':900,'affected_area_ha':9,'decisions':[
    dict(time_s=0,completed_at_s=90,aircraft_water_l=6137,order=dict(type='RETURN_TO_REFILL')),
    dict(time_s=100,completed_at_s=1000,aircraft_water_l=6137,order=dict(type='RETURN_TO_REFILL'))]}
fleet = {**base,'scenario_id':'fleet','aircraft_metrics':dict(total_water_dropped_l=12274),
    'burnout_time_s': [[90,None,180],[None,140,None]],  # the last cell still burned when the episode was cut at 180 s
    'aircraft_initial_state':[dict(index=i,position_m=[50 if i == 0 else 250,50],water_l=6137,capacity_l=6137,
                                  lost_at_s=130 if i == 1 else None) for i in range(2)],
    'aircraft_track':[dict(time_s=0,position_m=[50,50],aircraft_index=0),dict(time_s=90,position_m=[200,100],aircraft_index=0),
                      dict(time_s=0,position_m=[250,50],aircraft_index=1),dict(time_s=120,position_m=[50,100],aircraft_index=1)],
    'decisions':[dict(time_s=90,decision_time_s=0,aircraft_index=0,aircraft_water_l=0,order=dict(type='DROP',target_m=[200,100])),
                 dict(time_s=120,decision_time_s=0,aircraft_index=1,aircraft_water_l=0,order=dict(type='DROP',target_m=[50,100]))],
    'drops':[dict(time_s=90,aircraft_index=0,water_l=6137,position_m=[0,0],treated_cells=[[0,0]],burning_drop=True),
             dict(time_s=120,aircraft_index=1,water_l=6137,position_m=[50,100],treated_cells=[[1,0]])]}
short = {**base,'scenario_id':'brief','horizon_s':0.5,'arrival_time_s':[[0,None,0.5],[None,None,None]],'affected_area_ha':2,
    'aircraft_metrics':dict(total_water_dropped_l=0,total_flight_distance_km=0),'decisions':[],'drops':[],'aircraft_track':[]}
constant = {**base,'scenario_id':'constant','environment':None,'drops':[dict(time_s=90.25,position_m=[200,100])],'decisions':[
    dict(time_s=t,observation=dict(midflame_wind_to_m_s=wind),order=dict(type='HOLD')) for t,wind in [(30,[0,2.8]),(120,[4,0])]]}
finishing = [{**constant,'scenario_id':'finishing','policy':p} for p in ('blind_hold_aware_heuristic','finish_urgent_heuristic','finish_dimmest_heuristic')]
write_viewer_html([base,long,third,static,high,fleet,short,constant,*finishing],Path(sys.argv[1]))
`;
  execFileSync(process.env.PANDION_PYTHON || 'python3', ['-c', fixture, target], {cwd: path.resolve(__dirname, '..')});
  let browser;
  try {
    browser = await launch();
    const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
    await quietLoop(page);
    const errors = [];
    page.on('pageerror', error => errors.push(String(error)));
    await page.goto(pathToFileURL(target).href);
    const slider = page.locator('#time-slider');
    const canvas = page.locator('#map-canvas');

    // Default view: interactive WebGL scene in 3D.
    assert.equal(await page.locator('#view-3d').getAttribute('aria-pressed'), 'true');
    assert.equal(await canvas.getAttribute('data-renderer'), 'webgl');
    assert.equal(await page.locator('#condiciones').isVisible(), false);
    assert.equal(await page.locator('#datos').isVisible(), false);
    assert.equal(await page.locator('#inspector-action').textContent(), 'Hold');
    assert.equal(await page.getByText('Wildfire simulation replay', {exact:true}).isVisible(), true);
    assert.equal(await page.locator('#first-spread').textContent(), 'First spread at 01:00');
    assert.equal(await page.locator('#aircraft-order').isVisible(), true);
    const key = page.locator('#legend summary');
    assert.equal(await key.textContent(), 'Map key');
    await key.press('Enter');
    assert.equal(await page.getByRole('checkbox', {name:'Fire reported to controller'}).isVisible(), true);
    await key.press('Enter');
    const contrast = await page.evaluate(() => {
      const luma = (hex) => hex.trim().slice(1).match(/../g).map((c) => parseInt(c, 16) / 255)
        .map((x) => x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4)
        .reduce((l, x, i) => l + x * [0.2126, 0.7152, 0.0722][i], 0);
      const style = getComputedStyle(document.documentElement);
      return (luma(style.getPropertyValue('--control-edge')) + 0.05) / (luma(style.getPropertyValue('--bg')) + 0.05);
    });
    assert.ok(contrast >= 3, 'Timeline track and field outlines need 3:1 contrast');
    assert.ok(await page.evaluate(() => PandionViewer.views[0].renderer.terrain.mesh.geometry.index.count > 0));

    // Separate views keep the selected time; the timeline follows the conditions page.
    await page.locator('.nav-link[href="#condiciones"]').click();
    assert.equal(await page.locator('#condiciones').isVisible(), true);
    assert.equal(await canvas.isVisible(), false);
    assert.equal(await slider.isVisible(), true);
    await slider.fill('70');
    assert.match(await page.locator('#environment-temperature').textContent(), /27/);
    await page.locator('.nav-link[href="#datos"]').click();
    assert.equal(await page.locator('#datos').isVisible(), true);
    assert.equal(await page.locator('.nav-link[href="#datos"]').getAttribute('aria-current'), 'page');
    await page.locator('.nav-link[href="#mapa"]').click();
    assert.equal(await slider.inputValue(), '70');
    const fit = await canvas.evaluate(el => ({height: el.getBoundingClientRect().height, container: el.parentElement.getBoundingClientRect().height}));
    assert.ok(fit.height <= fit.container + 1, 'Canvas must fit its viewport after returning from a hidden view');

    // Scenario/policy boundaries, final metrics and causal environment values.
    await slider.fill('0');
    assert.equal(await page.locator('#scenario-select option').count(), 7);
    assert.equal(await slider.getAttribute('max'), '180');
    assert.match(await page.locator('#m-water').textContent(), /6,137/);
    assert.match(await page.locator('#m-flight').textContent(), /1\.5/);
    assert.equal(await page.locator('#environment-mode').textContent(), 'Station · intervals');
    assert.match(await page.locator('#environment-time').textContent(), /2025-08-15T12:00:00Z/);
    assert.match(await page.locator('#environment-wind').textContent(), /5(?:\.0)? m\/s · NE/);
    assert.match(await page.locator('#environment-temperature').textContent(), /24(?:\.0)? °C/);
    assert.equal(await page.locator('#environment-humidity').textContent(), '42 %');
    assert.equal(await page.locator('#environment-rain').textContent(), '0.2 mm');
    assert.match(await page.locator('#environment-moisture').textContent(), /8(?:\.0)? %/);
    assert.equal(await page.locator('#environment-elevation').textContent(), '300–340 m');
    assert.match(await page.locator('#environment-elevation-use').textContent(), /used by the physics/);
    assert.equal(await page.locator('#environment-observation').textContent(), 'Not available at this time.');
    assert.match(await page.locator('#hud-clock').textContent(), /12:00:00 UTC/);
    assert.match(await page.locator('#relief-badge').textContent(), /Terrain exaggerated ×1\.5/);

    // Three readouts by default; layers and the remaining panels open on request.
    assert.equal(await page.locator('#legend').getAttribute('open'), null);
    assert.equal(await page.locator('.readout').count(), 3);
    assert.match(await page.locator('#camera-hint').textContent(), /Drag to orbit/);
    assert.equal(await page.locator('#details').isVisible(), false);
    await page.locator('#details-toggle').click();
    assert.equal(await page.locator('#details-toggle').getAttribute('aria-expanded'), 'true');
    assert.equal(await page.locator('#chart-growth').isVisible(), true);
    await page.locator('#legend summary').click();
    await page.selectOption('#policy-select', '1');
    assert.equal(await page.locator('#environment-mode').textContent(), 'Constant synthetic wind');
    assert.match(await page.locator('#environment-wind').textContent(), /2 m\/s · E/);
    assert.equal(await page.locator('#environment-temperature').textContent(), '—');
    assert.match(await page.locator('#environment-elevation-use').textContent(), /DEM source and physics use not recorded/);
    await page.selectOption('#policy-select', '0');

    // Live state derived from the arrival raster and recorded aircraft data.
    await slider.fill('90');
    assert.equal(await page.locator('#live-area').textContent(), '2');
    assert.match(await page.locator('#live-drops').textContent(), /^1 drop$/);
    assert.match(await page.locator('#live-phase').textContent(), /Standby/);
    await slider.fill('150');
    assert.equal(await page.locator('#live-water').textContent(), '6,137');
    assert.match(await page.locator('#live-tank').textContent(), /0 \/ 6,137 L/);
    assert.equal(await page.evaluate(() => PandionViewer.views[0].renderer.aircraft.visible), true);

    // Independent aircraft tracks, water accounting and selected chase target.
    await page.selectOption('#scenario-select', 'fleet');
    await slider.fill('45');
    assert.equal(await page.locator('#inspector-time').textContent(), 'Issued 00:00');
    assert.match(await page.locator('#inspector-action').textContent(), /^PN-01 · Drop/);
    assert.equal(await page.locator('#inspector-status').textContent(), 'Heading to drop');
    assert.equal(await page.locator('#fleet-count').textContent(), '2 units');
    assert.equal(await page.locator('#fleet-body tr').count(), 2);
    assert.equal(await page.locator('#live-water').textContent(), '0');
    const planes = await page.evaluate(() => {
      const renderer = PandionViewer.views[0].renderer;
      return [...renderer.aircraftVisuals.values()].map(v => ({visible: v.aircraft.visible, position: v.aircraft.position.toArray()}));
    });
    assert.equal(planes.filter(p => p.visible).length, 2);
    assert.notDeepEqual(planes[0].position, planes[1].position);
    await slider.fill('89');
    const phaseBeforeDrop = await page.locator('#live-phase').textContent();
    const tankBeforeDrop = await page.locator('#live-tank').textContent();
    assert.equal(phaseBeforeDrop, 'Heading to drop');
    assert.equal(tankBeforeDrop, '6,137 / 6,137 L');
    await slider.fill('90');
    assert.notEqual(await page.locator('#live-phase').textContent(), phaseBeforeDrop);
    assert.notEqual(await page.locator('#live-tank').textContent(), tankBeforeDrop);
    assert.equal(await page.locator('#live-phase').textContent(), 'Available');
    assert.equal(await page.locator('#live-tank').textContent(), '0 / 6,137 L');
    assert.equal(await page.locator('#live-water').textContent(), '6,137');
    assert.equal(await page.locator('#live-front').textContent(), '1', 'A cell at its recorded burnout must leave the active count');
    assert.equal(await page.locator('#live-area').textContent(), '2', 'Burnout must leave cumulative burned area unchanged');
    assert.match(await page.locator('#fleet-body tr[data-aircraft-index="1"]').textContent(), /6,137/);
    await slider.fill('120');
    assert.equal((await page.locator('#live-water').textContent()).replace(/[., ]/g, ''), '12274');
    assert.match(await page.locator('#inspector-action').textContent(), /^PN-01 · Drop/);
    await page.selectOption('#fleet-select', '1');
    assert.match(await page.locator('#inspector-action').textContent(), /^PN-02 · Drop/);
    assert.equal(await page.locator('.decision-item.current').count(), 1);
    assert.equal(await page.evaluate(() => {
      const r = PandionViewer.views[0].renderer; return r.aircraft === r.aircraftVisuals.get(1).aircraft;
    }), true);
    assert.match(await page.locator('.decision-item').first().textContent(), /PN-01/);
    assert.match(await page.locator('.decision-item').nth(1).textContent(), /PN-02/);
    await slider.fill('130');
    assert.match(await page.locator('#fleet-body tr[data-aircraft-index="1"]').textContent(), /PN-02Unavailable—/);
    assert.equal(await page.locator('#live-phase').textContent(), 'Unavailable');
    assert.equal(await page.evaluate(() => PandionViewer.views[0].renderer.aircraftVisuals.get(1).aircraft.visible), false);
    assert.equal(await page.locator('#live-drops').textContent(), '2 drops');
    await slider.fill('129');
    assert.equal(await page.locator('#live-phase').textContent(), 'Available');
    assert.equal(await page.evaluate(() => PandionViewer.views[0].renderer.aircraftVisuals.get(1).aircraft.visible), true);
    // A lost aircraft leaves the map, so the camera and its notice belong to the one still flying.
    await slider.fill('180');
    assert.equal(await page.evaluate(() => PandionViewer.views[0].renderer.state.aircraft.index), 0);
    assert.equal(await page.locator('#live-front').textContent(), '1', 'A cell still burning when the episode ends is not out');
    assert.match(await page.locator('#live-front-label').textContent(), /Active fire/);
    // Weather without intervals is what the decisions observed; without either, the viewer says that it does not know.
    await page.selectOption('#scenario-select', 'constant');
    const jump = page.getByRole('combobox', {name:'Jump to a recorded water drop'});
    await jump.press('d');
    assert.equal(await slider.inputValue(), '90.25');
    assert.match(await page.locator('#inspector-status').textContent(), /Last drop at 01:30/);
    await slider.press('ArrowRight');
    assert.equal(await slider.inputValue(), '91.25', 'Arrows step one second when drops fall between seconds');
    await slider.press('ArrowLeft');
    assert.equal(await slider.inputValue(), '90.25');
    for (const [time, wind, cell] of [['0', 'Wind 2.8 m/s toward N', '2.8 m/s · N'], ['119', 'Wind 2.8 m/s toward N', '2.8 m/s · N'], ['120', 'Wind 4 m/s toward E', '4 m/s · E']]) {
      await slider.fill(time);
      assert.equal(await page.locator('#hud-conditions').textContent(), wind);
      assert.equal(await page.locator('#environment-wind').textContent(), cell);
    }
    assert.equal(await page.locator('#compass-wind-label').textContent(), '14 km/h');
    assert.equal(await page.locator('#environment-mode').textContent(), 'Constant wind');
    await page.evaluate(() => { for (const d of PandionViewer.views[0].replay.decisions) d.observation.midflame_wind_to_m_s = [0, 0]; });
    await slider.fill('0');
    assert.equal(await page.locator('#hud-conditions').textContent(), 'No wind');
    await page.evaluate(() => { for (const d of PandionViewer.views[0].replay.decisions) delete d.observation.midflame_wind_to_m_s; });
    await slider.fill('1');
    assert.equal(await page.locator('#hud-conditions').textContent(), 'Wind not recorded');
    assert.equal(await page.locator('#compass-wind-label').textContent(), 'wind not recorded');
    assert.equal(await page.locator('#environment-wind').textContent(), 'Wind not recorded');
    assert.match(await page.locator('#profile-foot').textContent(), /wind not recorded/);
    // Every written rule has its own name and colour.
    await page.selectOption('#scenario-select', 'finishing');
    assert.deepEqual(await page.locator('#policy-select option').allTextContents(), ['Fair rule · same observation', 'Finishing rule', 'Finishing rule · dimmest first']);
    const swatches = await page.locator('#growth-legend i').evaluateAll(items => items.map(i => i.style.background.match(/rgb\([^)]*\)/)[0]));
    assert.deepEqual(swatches, ['rgb(240, 199, 94)', 'rgb(163, 102, 255)', 'rgb(255, 79, 134)']);
    await page.selectOption('#scenario-select', 'brief');
    await slider.press('End');
    assert.equal(await slider.inputValue(), '0.5');
    assert.equal(await page.locator('#live-area').textContent(), '2');
    assert.equal(await page.locator('#live-water').textContent(), '0');
    assert.equal(await page.locator('#live-drops').textContent(), '0 drops');
    await page.selectOption('#scenario-select', 'rectangular');
    // Refill markers: only trips that ended within the episode.
    await page.selectOption('#policy-select', '2');
    assert.deepEqual(await page.evaluate(() => PandionViewer.views[0].renderer.state.refills), [[200, 100]]);
    await page.selectOption('#policy-select', '0');
    // Replays without completion data take tank and phase from the delivered aircraft state.
    assert.deepEqual(await page.evaluate(() => {
      const seen = (water_l, phase) => ({aircraft: {position_m: [0, 0], water_l, capacity_l: 6137, phase}});
      const [unit] = PandionFleet.derive({decisions: [
        {time_s: 0, observation: seen(6137, 'idle'), order: {type: 'DROP'}}, {time_s: 60, observation: seen(0, 'idle'), order: {type: 'RETURN_TO_REFILL'}},
        {time_s: 120, observation: seen(0, 'refilling'), order: {type: 'HOLD'}}, {time_s: 180, observation: seen(6137, 'idle'), order: {type: 'HOLD'}}],
        drops: [{time_s: 20, water_l: 6137}]});
      return [10, 30, 70, 130, 190].map(t => { const a = PandionFleet.at(unit, t); return [a.water, a.phase]; });
    }), [[6137, 'Heading to drop'], [0, 'Available'], [0, 'Heading to refill / refilling'], [0, 'Heading to refill / refilling'], [6137, 'Standby']]);
    await slider.fill('150');

    // Terrain geometry is relative to the minimum height: an absolute datum shift changes nothing.
    const heights = () => page.evaluate(() => Array.from(PandionViewer.views[0].renderer.terrain.heights).map(v => Math.round(v * 100)).join(','));
    const relief = await heights();
    await page.selectOption('#scenario-select', 'high');
    assert.equal(await heights(), relief);
    await page.selectOption('#scenario-select', 'rectangular');

    // Camera controls: zoom, reset, keyboard pan, 2D orthographic, chase.
    await settle(page);
    const home = await camera(page);
    await page.locator('#zoom-in').click();
    await settle(page);
    assert.notDeepEqual(await camera(page), home);
    await page.locator('#camera-reset').click();
    await settle(page);
    assert.deepEqual(await camera(page), home);
    await canvas.focus();
    await page.keyboard.press('ArrowRight');
    assert.notDeepEqual((await camera(page)).target, home.target);
    assert.equal(await canvas.evaluate(el => ['s', '+', '0'].some(key => !el.dispatchEvent(new KeyboardEvent('keydown', {key, metaKey: true, bubbles: true, cancelable: true})))), false,
      'Browser shortcuts must pass through the focused map');
    await page.keyboard.press('Home');
    await settle(page);
    assert.deepEqual(await camera(page), home);
    await page.locator('#map-scale i').waitFor();  // drawn with the next frame, which a busy computer delays

    // Pointing at a cell reads its slope, and an image decoded late repaints the ground.
    const map = await page.locator('#map-canvas').boundingBox();
    await page.mouse.move(map.x + map.width / 2, map.y + map.height / 2);
    await page.waitForFunction(() => /Slope \d+°/.test(document.getElementById('map-tooltip').textContent));
    assert.equal(await page.evaluate(() => {
      const {painter} = PandionViewer.views[0].renderer, base = painter.base;
      let painted = 0; painter.base = (style) => { painted++; return base.call(painter, style); };
      window.dispatchEvent(new Event('pandion-imagery-ready')); painter.base = base; return painted;
    }), 1);

    // Layers and colour styles change the rendered texture.
    const before = (await settle(page, 90, true))[0];
    await page.locator('#layer-contours').uncheck();
    assert.notEqual((await settle(page, 90, true))[0], before);
    await page.locator('#layer-contours').check();
    await page.selectOption('#terrain-style', 'elevation');
    assert.match(await page.locator('#terrain-color-key').textContent(), /300–340 m/);
    await page.selectOption('#terrain-style', 'slope');
    assert.match(await page.locator('#terrain-color-key').textContent(), /Slope/);
    await page.selectOption('#terrain-style', 'fuel');
    await page.locator('#view-2d').click();
    await settle(page);
    assert.equal((await camera(page)).ortho, true);
    assert.equal(await page.locator('#view-2d').getAttribute('aria-pressed'), 'true');
    await page.locator('#view-3d').click();
    await page.locator('#cam-chase').click();
    assert.equal(await page.evaluate(() => PandionViewer.cameraMode), 'chase');
    await page.locator('#view-3d').click();

    // Causal decision inspector and delivered observations.
    await slider.fill('120');
    assert.match(await page.locator('#environment-time').textContent(), /2025-08-15T12:02:00Z/);
    assert.match(await page.locator('#environment-wind').textContent(), /8(?:\.0)? m\/s · N/);
    assert.equal(await page.locator('#environment-rain').textContent(), '1.5 mm');
    assert.match(await page.locator('#environment-source').textContent(), /available at close t = 180 s/);
    assert.match(await page.locator('#environment-observation').textContent(), /24(?:\.0)? °C/);
    assert.equal(await page.locator('#inspector-action').textContent(), 'Hold');
    assert.match(await page.locator('#inspector-time').textContent(), /01:00/);
    assert.equal(await page.locator('.decision-item.current').count(), 1);
    await slider.fill('150');
    assert.match(await page.locator('#inspector-action').textContent(), /Drop/);
    assert.match(await page.locator('#inspector-observation').textContent(), /2 cells/);
    await slider.fill('120');
    const texture = () => page.evaluate(() => PandionViewer.views[0].renderer.painter.color.toDataURL());
    const simulator = await texture();
    await page.selectOption('#state-select', 'observation');
    assert.notEqual(await texture(), simulator);
    await page.selectOption('#state-select', 'simulator');

    // Strict two-policy comparison with pair-specific horizons and a shared camera.
    await page.locator('.nav-link[href="#comparacion"]').click();
    assert.equal(await page.locator('#map-panels canvas').count(), 2);
    assert.equal(await page.locator('.nav-link[href="#comparacion"]').getAttribute('aria-current'), 'page');
    assert.equal(await slider.getAttribute('max'), '600');
    assert.equal(await page.locator('#compare-policy-select option').count(), 2);
    assert.equal(await page.locator('.compare-table tbody tr').count(), 2);
    assert.equal(await page.locator('.compare-summary').count(), 0, 'Different durations cannot be ranked by final area');
    await page.evaluate(() => {
      const peer = PandionViewer.views[1].replay; peer.horizon_s = 180; peer.affected_area_ha = 2;
    });
    await page.locator('#compare-policy-select').dispatchEvent('change');
    assert.equal(await page.locator('.compare-summary').textContent(), 'Heurística de prueba burned 1 ha less than PPO de prueba.');
    await page.evaluate(() => {
      const peer = PandionViewer.views[1].replay; peer.horizon_s = 600; peer.affected_area_ha = 3;
    });
    await page.locator('#compare-policy-select').dispatchEvent('change');
    await page.selectOption('#compare-policy-select', '2');
    assert.equal(await page.locator('#map-panels canvas').count(), 2);
    assert.equal(await slider.getAttribute('max'), '900');
    assert.match(await page.locator('.map-panel-title').nth(1).textContent(), /Tercera/);
    await page.selectOption('#compare-policy-select', '1');
    assert.equal(await slider.getAttribute('max'), '600');
    await page.locator('#zoom-in').click();
    await settle(page);
    assert.deepEqual(await camera(page, 0), await camera(page, 1));
    await page.locator('.map-panel-title').nth(1).click();
    assert.equal(await page.locator('#policy-select').inputValue(), '1');
    assert.equal(await page.locator('#map-panels canvas').count(), 2);
    assert.equal(await page.locator('.selected-policy .map-panel-title').textContent(), 'Heurística de prueba');
    assert.equal(await page.locator('.map-panel-scale').count(), 2);
    await page.selectOption('#policy-select', '0');
    await slider.fill('500');
    const nowCell = page.locator('.compare-table tbody tr').first().locator('td').first();
    assert.equal(await nowCell.textContent(), '3Ended 03:00');
    assert.deepEqual(await page.locator('.compare-table tbody td:nth-child(3)').allTextContents(), ['3at 03:00', '3at 10:00'], 'Final areas at different times must say so');
    await page.setViewportSize({width: 1280, height: 860});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 1280);
    assert.equal(await page.evaluate(() => [...document.querySelectorAll('.header-controls label, .header-controls select')].filter(e => e.offsetParent)
      .every((e, i, all) => !i || e.getBoundingClientRect().left >= all[i - 1].getBoundingClientRect().right)), true, 'Header controls overlap');
    await page.setViewportSize({width: 1440, height: 1000});
    assert.equal(await page.locator('#live-area').textContent(), '3');
    await page.locator('.nav-link[href="#mapa"]').click();
    assert.equal(await slider.getAttribute('max'), '180');
    assert.equal(await slider.inputValue(), '180');
    assert.equal(await page.locator('#map-panels canvas').count(), 1);

    // Historical cartography without an episode.
    await page.selectOption('#scenario-select', 'static');
    assert.equal(await page.locator('#map-panels canvas').count(), 1);
    assert.equal(await page.locator('#compare-card').isVisible(), false);
    assert.equal(await slider.getAttribute('max'), '0');
    assert.equal(await page.locator('#btn-play').isDisabled(), true);
    assert.equal(await page.locator('#m-area').textContent(), '—');
    assert.equal(await page.locator('#environment-mode').textContent(), 'Initial conditions · no episode');
    assert.equal(await page.evaluate(() => PandionViewer.views[0].renderer.aircraft.visible), false);
    await page.locator('.nav-link[href="#comparacion"]').click();
    assert.match(await page.locator('#comparison-results').textContent(), /does not have two episodes/);
    await page.locator('.nav-link[href="#mapa"]').click();

    // Orbit drag, playback and reset.
    await page.selectOption('#scenario-select', 'rectangular');
    const box = await canvas.boundingBox();
    await page.emulateMedia({reducedMotion:'reduce'});
    assert.equal(await page.evaluate(() => PandionViewer.views[0].renderer.reducedMotion), true);
    const initialPose = await camera(page);
    await canvas.press('Shift+ArrowLeft');
    const keyboardPose = await camera(page);
    assert.notDeepEqual(keyboardPose.position, initialPose.position);
    assert.deepEqual(keyboardPose.target, initialPose.target);
    await page.emulateMedia({reducedMotion:'no-preference'});
    const beforeOrbit = await camera(page);
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2 + 60, box.y + box.height / 2 + 20, {steps: 6});
    await page.mouse.up();
    await settle(page);
    assert.notDeepEqual(await camera(page), beforeOrbit);
    await page.locator('#camera-reset').click();
    await page.locator('#btn-play').click();
    await page.waitForFunction(() => Number(document.querySelector('#time-slider').value) > 0);
    assert.equal(await page.locator('#btn-play').getAttribute('aria-label'), 'Pause');
    assert.deepEqual(await page.evaluate(() => ['.i-play', '.i-pause'].map(s => getComputedStyle(document.querySelector('#btn-play ' + s)).display)), ['none', 'inline']);
    await page.locator('#btn-play').click();
    await page.locator('#btn-reset').click();
    assert.equal(await slider.inputValue(), '0');

    // Narrow layout without horizontal overflow.
    await page.locator('.nav-link[href="#comparacion"]').click();
    await page.setViewportSize({width: 390, height: 844});
    await page.evaluate(() => window.scrollTo(0, 0));
    const transportBottom = await page.locator('#timeline').evaluate(el => el.getBoundingClientRect().bottom);
    assert.ok(transportBottom <= 844, 'The entire timeline fits on the first phone screen');
    assert.ok(await slider.evaluate(el => el.getBoundingClientRect().height >= 24));
    const narrow = await page.evaluate(() => ({width: innerWidth, scroll: document.documentElement.scrollWidth}));
    assert.equal(narrow.scroll, narrow.width);
    assert.equal(await page.locator('#relief-badge').isVisible(), true, 'The exaggeration label must stay visible at every width');
    assert.equal(await page.locator('#map-panels canvas').count(), 2);
    const policy = await page.locator('#policy-select').boundingBox();
    const reference = await page.locator('#compare-policy-select').boundingBox();
    assert.ok(policy.y + policy.height <= reference.y && policy.width === reference.width,
      'Comparison selectors have the full available width on a small phone');
    if (await page.locator('#legend[open]').count()) await key.press('Enter');
    await page.setViewportSize({width: 320, height: 844});
    for (const view of ['comparacion', 'mapa']) {
      await page.locator(`.nav-link[href="#${view}"]`).press('Enter');
      const positions = await page.evaluate(() => {
        const box = selector => document.querySelector(selector).getBoundingClientRect();
        return {navRight: box('.main-nav').right, linkRight: box('[href="#datos"]').right,
          keyRight: box('#legend').right, dockLeft: box('.cam-dock').left};
      });
      assert.ok(positions.linkRight <= positions.navRight, 'The last section label fits without horizontal scrolling');
      assert.ok(positions.keyRight < positions.dockLeft, 'Map key stays clear of the camera controls');
    }
    await page.setViewportSize({width: 390, height: 844});
    for (const view of ['condiciones', 'datos', 'mapa']) {
      await page.locator(`.nav-link[href="#${view}"]`).click();
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
    }
    assert.equal((await page.locator('body').textContent()).includes('[object Object]'), false);
    await page.goto(pathToFileURL(target).href + '#datos');
    await page.reload();
    assert.equal(await page.locator('#datos').isVisible(), true);
    assert.equal(await page.locator('.workspace').isVisible(), false);
    assert.deepEqual(errors, []);

    // Explicit compatibility path when WebGL is unavailable.
    const fallbackBrowser = await launch(NO_WEBGL);
    try {
      const fallbackPage = await fallbackBrowser.newPage();
      await quietLoop(fallbackPage);
      const fallbackErrors = [];
      fallbackPage.on('pageerror', error => fallbackErrors.push(String(error)));
      await fallbackPage.goto(pathToFileURL(target).href);
      assert.equal(await fallbackPage.locator('#map-canvas').getAttribute('data-renderer'), 'canvas-fallback');
      assert.match(await fallbackPage.locator('#renderer-status').textContent(), /WebGL unavailable/);
      await fallbackPage.locator('#view-2d').click();
      assert.equal(await fallbackPage.locator('#map-canvas').getAttribute('data-renderer'), '2d');
      await fallbackPage.locator('#time-slider').fill('150');
      assert.equal(await fallbackPage.locator('#time-display').textContent(), '02:30');
      assert.deepEqual(await fallbackPage.locator('.readout b span').allTextContents(), ['3', '3', '6,137'], 'The figures do not need WebGL');
      assert.deepEqual(fallbackErrors, []);
    } finally { await fallbackBrowser.close(); }
    console.log(`Runtime: Node ${process.version}; Chromium ${browser.version()}`);
    console.log('Browser checks: WebGL scene, scenario/policy boundaries, live fire/aircraft state, datum-invariant terrain, camera zoom/reset/keyboard/2D/chase/orbit, layers and colour styles, causal decision inspector, observation state, strict two-policy comparison with shared camera, static cartography, playback, view navigation, 390px layout, WebGL fallback, no runtime errors: OK');
  } finally {
    if (browser) await browser.close();
    fs.rmSync(directory, {recursive: true, force: true});
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
