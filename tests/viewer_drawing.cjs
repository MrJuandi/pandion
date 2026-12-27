// Node-only checks of what the viewer keeps between frames; no browser and no packages. Run by test_viewer_drawing.py.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const source = (name) => fs.readFileSync(path.join(__dirname, '../pandion/viewer_assets', name), 'utf8');
let seed = 1;
const random = () => (seed = seed * 48271 % 2147483647) / 2147483647;
const pick = (list) => list[Math.floor(random() * list.length)];

// --- FireField: an updated raster must have the same bytes and flames as one computed from nothing ---------------
const window = {THREE: {Vector3: class { normalize() { return this; } }, Color: class {}}};
new Function('window', source('landscape.js'))(window);   // not node:vm, whose globals are far slower
const {FireField} = window.PandionLandscape;

function world(rows, cols) {
  const cells = () => [Math.floor(random() * rows), Math.floor(random() * cols)];
  const r = {grid: {rows, cols, cell_size_m: 100}, arrival_time_s: Array.from({length: rows}, () => Array.from({length: cols}, () => Math.floor(random() * 600) - 50))};
  const state = {now: 0, mode: 'combined', layers: {burn: true, front: true, drops: true, reports: true}, drops: [], reports: [], reportsTime: 0};
  const fire = {burned: new Uint8Array(rows * cols), count: 0, front: []};
  return {r, state, fire, exact: false, field: new FireField(r), cells};
}
/** One change, as playing, scrubbing or a switch of the controls makes it. */
function change(w) {
  const {state, fire, r} = w, {rows, cols} = r.grid;
  const what = pick(['step', 'step', 'step', 'jump', 'back', 'front', 'drop', 'report', 'layer', 'mode', 'exact']);
  if (what === 'step') state.now += pick([1, 10, 30]);
  if (what === 'jump') state.now = Math.floor(random() * 700);
  if (what === 'back') state.now = Math.max(0, state.now - 100);
  for (let i = 0; i < rows * cols; i++) fire.burned[i] = r.arrival_time_s[Math.floor(i / cols)][i % cols] <= state.now ? 1 : 0;
  fire.count = fire.burned.reduce((a, b) => a + b, 0);
  if (what === 'front') fire.front = Array.from({length: Math.floor(random() * 5)}, () => { const [row, col] = w.cells(); return {row, col, age: random() * 2000}; });
  if (what === 'drop') state.drops = random() < 0.3 ? state.drops.slice(0, -1) : [...state.drops, {cells: [w.cells(), w.cells(), [-1, cols]]}];
  if (what === 'report') { state.reports = Array.from({length: Math.floor(random() * 4)}, w.cells); state.reportsTime++; }
  if (what === 'layer') { const name = pick(Object.keys(state.layers)); state.layers = {...state.layers, [name]: !state.layers[name]}; }
  if (what === 'mode') state.mode = pick(['combined', 'observation', 'historical']);
  if (what === 'exact') w.exact = !w.exact;
}

let updates = 0;
for (const [rows, cols, steps] of [[7, 9, 600], [2, 2, 100], [1, 5, 60], [5, 1, 60]]) {
  const worlds = [world(rows, cols), world(rows, cols)];   // two replays or policies, each with its own field
  let shown = worlds[0];
  for (let step = 0; step < steps; step++) {
    const w = random() < 0.1 ? pick(worlds) : shown;
    if (w !== shown) w.field.key = '';   // what Landscape.setState does when it shows another replay again
    shown = w;
    change(w);
    if (!w.field.update(w.state, w.fire, w.exact)) continue;
    const full = new FireField(w.r);
    full.update(w.state, w.fire, w.exact);
    assert.ok(Buffer.from(w.field.data.buffer).equals(Buffer.from(full.data.buffer)), `raster differs: ${rows}x${cols}, step ${step}`);
    assert.equal(JSON.stringify(w.field.flames), JSON.stringify(full.flames), `flames differ: ${rows}x${cols}, step ${step}`);
    updates++;
  }
}
assert.ok(updates > 300, `only ${updates} updates were compared`);

// Only pixels beside a changed cell are written again: a mark far from the change stays.
const quiet = world(8, 8), update = () => quiet.field.update(quiet.state, quiet.fire, false);
update();
quiet.field.data[2] = 123;
quiet.state.drops = [{cells: [[7, 7]]}];
assert.equal(update(), true);
assert.equal(quiet.field.data[2], 123, 'a pixel far from the change was computed again');
assert.ok(quiet.field.data[quiet.field.data.length - 2] > 0, 'the changed cell was not drawn');

// --- fmt: the same text as toLocaleString, with one formatter for each number of digits -------------------------
const viewer = source('viewer.js');
const lines = viewer.slice(viewer.indexOf('  const formats = new Map()'), viewer.indexOf('  const clock = '));
let built = 0;
const counting = {NumberFormat: function (...a) { built++; return new Intl.NumberFormat(...a); }};
const fmt = new Function('Intl', `const finite = (n) => typeof n === 'number' && Number.isFinite(n);\n${lines}\nreturn fmt;`)(counting);
const expected = (n, digits = 1) => Number.isFinite(n) ? n.toLocaleString('en-US', {maximumFractionDigits: digits}) : '—';
const values = [0, -0, -0.04, 0.05, 0.005, 2.5, -2.5, 999.9995, 1234567.891, -1e15, 1e21, 1.7e308, 5e-324, Number.MAX_SAFE_INTEGER, NaN, Infinity, -Infinity, null, undefined, '12'];
for (let i = 0; i < 2000; i++) values.push((random() - 0.5) * 10 ** Math.floor(random() * 12 - 4));
for (const n of values) {
  assert.equal(fmt(n), expected(n), `fmt(${n})`);
  for (const digits of [3, 0, 2, 1]) assert.equal(fmt(n, digits), expected(n, digits), `fmt(${n}, ${digits})`);
}
assert.equal(built, 4);
console.log(`Viewer drawing checks: ${updates} fire rasters equal to full ones, number formatting unchanged: OK`);
