/* Record the README pictures: node site/render_readme.cjs
 *
 * Run it after site/render_media.cjs. Writes docs/assets/three-controllers.gif from the comparison on the project page
 * and docs/assets/viewer-3d.jpg from site/viewer.html. Needs Playwright, Chrome with a GPU and ffmpeg.
 */
const {chromium} = require('playwright');
const {execFileSync} = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

const FRAMES = 60, HOLD = 12, assets = path.join(__dirname, '..', 'docs', 'assets');

(async () => {
  const browser = await chromium.launch({headless: true, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'],
    ...(process.env.PANDION_CHROMIUM_EXECUTABLE ? {executablePath: process.env.PANDION_CHROMIUM_EXECUTABLE} : {channel: 'chrome'})});
  const frames = fs.mkdtempSync(path.join(os.tmpdir(), 'pandion-readme-'));
  try {
    const page = await browser.newPage({viewport: {width: 1200, height: 900}});
    await page.goto(pathToFileURL(path.join(__dirname, 'index.html')).href);
    await page.evaluate(() => document.fonts.ready);
    await page.evaluate(() => document.querySelector('.panels').scrollIntoView({behavior: 'instant', block: 'center'}));
    await page.waitForFunction(() => !document.getElementById('play').disabled);
    const clip = await page.evaluate(() => {
      const panels = document.querySelector('.panels').getBoundingClientRect(), bar = document.querySelector('.transport').getBoundingClientRect();
      return {x: panels.left - 16, y: panels.top - 16, width: panels.width + 32, height: bar.bottom - panels.top + 32};
    });
    for (let i = 0; i < FRAMES; i++) {
      await page.locator('#scrub').fill(String(Math.round(3600 * i / (FRAMES - 1))));
      await page.evaluate(() => document.activeElement.blur());      // no focus ring in the picture
      await page.waitForFunction(() => [...document.querySelectorAll('.panel video')].every((v) => v.paused && !v.seeking));
      await page.waitForTimeout(60);                                // the decoded frame reaches the screen
      await page.screenshot({path: path.join(frames, `${String(i).padStart(3, '0')}.png`), clip});
    }
    execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', '10', '-i', path.join(frames, '%03d.png'), '-vf',
      `tpad=stop_mode=clone:stop=${HOLD},scale=900:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle`,
      path.join(assets, 'three-controllers.gif')], {stdio: 'inherit'});

    const viewer = await browser.newPage({viewport: {width: 1600, height: 950}});
    await viewer.goto(pathToFileURL(path.join(__dirname, 'viewer.html')).href);
    await viewer.waitForFunction(() => { const land = window.PandionViewer?.views[0].renderer.terrain; return land?.isLandscape && land.trees && land.data.far.ready; });
    await viewer.locator('#time-slider').fill('2160');
    await viewer.evaluate(() => document.activeElement.blur());
    await viewer.waitForTimeout(4000);                              // smoke builds up and the opening camera move ends
    await viewer.screenshot({path: path.join(assets, 'viewer-3d.jpg'), type: 'jpeg', quality: 88});
  } finally { await browser.close(); fs.rmSync(frames, {recursive: true, force: true}); }
})().catch((error) => { console.error(error); process.exitCode = 1; });
