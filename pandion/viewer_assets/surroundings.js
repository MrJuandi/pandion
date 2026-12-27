/* The surrounding landscape arrives in the last script. Keep the map neutral on a quick open and let
 * the reader use the terrain model while the landscape takes longer. Only landscape bundles carry this file.
 */
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  // The 2D compatibility map has no 3D renderer and never draws surroundings.
  const scenes = () => window.PandionViewer.views.map((v) => v.renderer).filter((s) => s.renderer);
  const waiting = (r) => Boolean(r?.display_landscape_id);
  const framed = (s) => s.frameBounds || {x: s.W / 2, y: s.H / 2, radius: s.extent * 0.4};

  let styleChosen = false;
  $('terrain-style').addEventListener('change', () => { styleChosen = true; });

  // Whether the reader has moved the map; if not, the ground opens on its own view.
  let moved = false;
  const move = () => { moved = true; reveal(); };
  for (const type of ['pointerdown', 'wheel', 'dblclick']) $('map-panels').addEventListener(type, move, {capture: true, passive: true});
  $('map-panels').addEventListener('keydown', (e) => { if (/^(Arrow|[-+=wasd]$)/.test(e.key)) move(); }, true);
  for (const id of ['zoom-in', 'zoom-out', 'view-3d', 'view-2d', 'cam-chase', 'cam-front']) $(id).addEventListener('click', move);
  $('camera-reset').addEventListener('click', () => { moved = false; reveal(); });

  const note = document.createElement('div');
  note.className = 'renderer-status'; note.id = 'surroundings-status'; note.setAttribute('role', 'status');
  let arrived = false, preview = false, complete = false, failed = false, timer;
  function sync() {
    if (complete || !scenes().some(s => waiting(s.r))) { note.remove(); return; }
    note.classList.toggle('landscape-loading', !preview);
    note.textContent = failed ? 'The real surroundings did not load. The terrain model is shown.'
      : preview ? 'Terrain preview · loading the real landscape…' : 'Loading the landscape…';
    if (!note.isConnected) $('map-stage').append(note);
  }
  function reveal() {
    if (complete || preview) return;
    preview = true;
    clearTimeout(timer);
    sync();
  }
  function start() {
    $('layer-contours').checked = false;
    $('relief-scale').value = '1';
    $('relief-scale').dispatchEvent(new Event('change'));
    // Open on the view that the real ground has, so that nothing jumps when it arrives (see resetCamera).
    for (const s of scenes().filter(s => waiting(s.r))) {
      const f = framed(s), dist = clamp(f.radius * 2.15, s.extent * 0.35, s.extent * 1.1) * Math.max(1, 1.25 * s.size[1] / s.size[0]);
      const polar = 75 * Math.PI / 180, azimuth = -38 * Math.PI / 180;
      const target = s.world(f.x, f.y), position = target.clone();
      position.x += Math.sin(azimuth) * Math.sin(polar) * dist; position.y += Math.cos(polar) * dist; position.z += Math.cos(azimuth) * Math.sin(polar) * dist;
      s.transition = null; s.camera.position.copy(position); s.controls.target.copy(target); s.controls.update();
    }
    timer = setTimeout(reveal, 1200);
    sync();
  }
  function fail() { failed = true; reveal(); sync(); }
  // The parser has finished: if the last script did not run, the page is incomplete.
  document.addEventListener('DOMContentLoaded', () => { if (!arrived) fail(); });

  async function show(data) {
    await window.PandionLandscape.prepare(data);
    Object.assign(LANDSCAPE, data);
    const kept = scenes().filter(s => waiting(s.r)).map((s) => {
      const f = framed(s), keep = moved || s.mode !== '3d';
      s.exaggeration = undefined;   // makes the refresh below build the ground of this scene again
      return {s, f, mode: s.mode, ground: s.heightAt(f.x, f.y), camera: keep ? s.cameraState() : null};
    });
    if (!styleChosen) $('terrain-style').value = 'imagery';
    $('relief-scale').dispatchEvent(new Event('change'));   // redraws the page; time and playback go on
    // A view the reader moved stays where it was over the ground, which now has its real height.
    for (const {s, f, mode, ground, camera} of kept) {
      if (!camera || !s.terrain?.isLandscape) continue;
      const lift = s.heightAt(f.x, f.y) - ground;
      camera.position.y += lift; camera.target.y += lift;
      s.applyCameraState(camera);
      s.mode = mode; s.onModeChange?.(mode);
    }
    complete = true;
    clearTimeout(timer);
    sync();
  }
  window.PandionSurroundings = (data) => { arrived = true; show(data).catch(fail); };
  Object.assign(window.PandionSurroundings, {start, sync, reveal, waiting});
  Object.defineProperty(window.PandionSurroundings, 'preview', {get: () => preview || complete});
})();
