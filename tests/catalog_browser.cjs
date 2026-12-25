// Optional browser check of the experiment catalog page: requires Node, Playwright and Chromium.
const {launch} = require('./browser_helpers.cjs');
const {execFileSync} = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const assert = require('node:assert/strict');

(async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'pandion-catalog-')), target = path.join(directory, 'catalog.html');
  execFileSync(process.env.PANDION_PYTHON || 'python', ['-c', `
import sys
from pathlib import Path
from pandion.experiment_catalog import write_catalog
entries = [dict(kind='replay', path=f'/runs/episode-{i}-with-a-long-file-name.json', sha256=f'{i}' * 64, policy='rule <b>' if i else 'network') for i in range(3)]
write_catalog(dict(entries=entries, errors=[dict(path='/runs/cut.json', error='<i>unexpected end</i>')]), Path(sys.argv[1]).with_suffix('.json'), Path(sys.argv[1]))
`, target], {cwd: path.resolve(__dirname, '..')});
  const browser = await launch();
  try {
    for (const width of [390, 1280]) {
      const page = await browser.newPage({viewport: {width, height: 800}});
      const problems = [];
      page.on('pageerror', error => problems.push(error.message));
      await page.goto(pathToFileURL(target).href);
      await page.locator('tbody details').first().locator('summary').click();
      const [content, visible] = await page.evaluate(() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]);
      assert.ok(content <= visible, `the page is ${content} px wide on a ${width} px screen`);
      assert.equal(await page.locator('#count').textContent(), '3 of 3 records');
      await page.fill('#search', 'NETWORK');
      assert.equal(await page.locator('#count').textContent(), '1 of 3 records');
      assert.equal(await page.locator('tbody tr:visible').count(), 1);
      const unread = page.locator('details', {hasText: 'could not be read: 1'});
      await unread.locator('summary').click();
      assert.equal(await unread.locator('li').textContent(), 'cut.json: <i>unexpected end</i>');
      assert.deepEqual(problems, []);
      await page.close();
    }
    console.log('Catalog browser checks passed');
  } finally {
    await browser.close();
    fs.rmSync(directory, {recursive: true, force: true});
  }
})().catch(error => { console.error(error); process.exit(1); });
