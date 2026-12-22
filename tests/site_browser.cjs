// Browser checks for the project page: the figures shown must belong to the video frame on screen.
const {chromium} = require('playwright');
const {createServer} = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

const site = path.join(__dirname, '..', 'site');
const types = {'.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.mp4': 'video/mp4', '.jpg': 'image/jpeg'};
// No byte ranges on purpose, like `python3 -m http.server`.
const server = createServer((request, response) => {
  const file = path.join(site, new URL(request.url, 'http://x').pathname);
  if (!file.startsWith(site) || !fs.existsSync(file)) { response.writeHead(404); response.end(); return; }
  response.writeHead(200, {'Content-Type': types[path.extname(file)] || 'application/octet-stream'}); fs.createReadStream(file).pipe(response);
});

(async () => {
  await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
  const url = `http://127.0.0.1:${server.address().port}/index.html`;
  // Google Chrome (or another build with H.264) is needed to play the clips.
  const browser = await chromium.launch({headless: true, ...(process.env.PANDION_CHROMIUM_EXECUTABLE ? {executablePath: process.env.PANDION_CHROMIUM_EXECUTABLE} : {channel: 'chrome'})});
  const errors = [];
  const open = async (options) => {
    const page = await browser.newPage(options);
    page.on('pageerror', (error) => errors.push(String(error)));
    await page.route(/fonts\.g/, (route) => route.abort());
    await page.goto(url); return page;
  };
  const state = (page) => page.evaluate(() => {
    const burned = (key, time) => PANDION_EPISODE.runs[key].arrival.flat().filter((a) => a != null && a <= time).length;
    const clock = document.getElementById('clock').textContent.split(':'), shown = Number(clock[0]) * 60 + Number(clock[1]);
    return {shown, scrub: Number(document.getElementById('scrub').value), panels: [...document.querySelectorAll('.panel video')].map((v) => ({key: v.dataset.run, at: v.currentTime, duration: v.duration,
      ha: Number(document.querySelector(`[data-live="${v.dataset.run}"]`).textContent), expected: [burned(v.dataset.run, shown), burned(v.dataset.run, shown + 1)]}))};
  });
  try {
    const page = await open({viewport: {width: 1280, height: 800}});
    await page.waitForFunction(() => document.getElementById('hero-video').currentTime > 0.3);
    const hero = await page.evaluate(() => ({at: document.getElementById('hero-video').currentTime, time: document.getElementById('h-time').textContent}));
    const seconds = Number(hero.time.split(':')[0]) * 60 + Number(hero.time.split(':')[1]);
    assert(Math.abs(seconds - (1500 + hero.at * 50)) < 12, `hero clock ${hero.time} at ${hero.at}`);

    await page.evaluate(() => document.querySelector('.panels').scrollIntoView({behavior: 'instant'}));
    await page.waitForFunction(() => !document.getElementById('play').disabled);
    await page.waitForFunction(() => document.querySelector('.panel video').currentTime > 16);
    const live = await state(page), positions = live.panels.map((p) => p.at);
    assert(Math.max(...positions) - Math.min(...positions) < 0.25, `panels out of step: ${positions}`);
    for (const p of live.panels) assert(p.ha >= p.expected[0] - 2 && p.ha <= p.expected[1] + 2, JSON.stringify(p));

    for (const time of [0, 600, 1800, 3000, 3600]) {
      await page.locator('#scrub').fill(String(time));
      await page.waitForFunction(() => [...document.querySelectorAll('.panel video')].every((v) => v.paused && !v.seeking));
      const at = await state(page);
      assert.equal(at.shown, time);
      for (const p of at.panels) {
        assert(Math.abs(p.duration - 45) < 0.1); assert(Math.abs(p.at * 80 - time) < 6, JSON.stringify(p));
        assert(p.ha === p.expected[0], JSON.stringify(p));
      }
    }
    assert.deepEqual((await state(page)).panels.map((p) => p.ha), [166, 279, 336]);

    const calm = await open({viewport: {width: 390, height: 844}, reducedMotion: 'reduce'});
    await calm.evaluate(() => document.querySelector('.panels').scrollIntoView());
    await calm.waitForFunction(() => !document.getElementById('play').disabled);
    const still = await calm.evaluate(() => ({hero: document.getElementById('hero-video').currentSrc, paused: [...document.querySelectorAll('.panel video')].every((v) => v.paused), wide: document.documentElement.scrollWidth}));
    assert.equal(still.hero, ''); assert(still.paused); assert(still.wide <= 390);
    assert.deepEqual(errors, []);
    console.log('project page checks passed');
  } finally { await browser.close(); server.close(); }
})().catch((error) => { console.error(error); process.exitCode = 1; });
