// Shared by the browser checks of the 3D viewer. Drawing every frame in software starves the page, so frames are drawn on request.
const {chromium} = require('playwright');

const SOFTWARE_3D = ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
const NO_WEBGL = ['--disable-webgl', '--disable-3d-apis'];
const launch = (args = SOFTWARE_3D) => chromium.launch({headless: true, args,
  ...(process.env.PANDION_CHROMIUM_EXECUTABLE ? {executablePath: process.env.PANDION_CHROMIUM_EXECUTABLE} : {})});

/** Call before opening a page: long waits for busy computers, and the viewer's own loop moves the camera and the labels without drawing. */
const quietLoop = async (page) => {
  page.setDefaultTimeout(120000);
  await page.addInitScript(() => {
    const request = window.requestAnimationFrame;
    window.requestAnimationFrame = (callback) => request(callback.name !== 'loop' ? callback : (t) => {
      const renderers = (window.PandionViewer?.views || []).map(v => v.renderer.renderer).filter(Boolean), draw = renderers.map(gl => gl.render);
      renderers.forEach(gl => { gl.render = () => {}; });
      try { callback(t); } finally { renderers.forEach((gl, i) => { gl.render = draw[i]; }); }
    });
  });
};

/** Advance the scene by whole frames (camera moves, damping). With `draw`, draw the last one and return a picture per panel. */
const settle = (page, frames = 90, draw = false) => page.evaluate(({frames, draw}) => {
  const start = performance.now();
  for (const {renderer} of PandionViewer.views) {
    const gl = renderer.renderer, render = gl.render;
    gl.render = () => {};
    try { for (let i = 0; i < frames; i++) renderer.frame(start + i * 16); } finally { gl.render = render; }
    if (draw) renderer.frame(start + frames * 16);
  }
  return draw ? PandionViewer.views.map(v => v.renderer.canvas.toDataURL()) : null;
}, {frames, draw});

module.exports = {launch, quietLoop, settle, NO_WEBGL};
