// Walks every sample and every chart offered for it in the built page, and measures the drawn
// width against the card: a chart narrower than 93% of it, wider than it, or one that could not
// be drawn, is listed. Tables are checked to exist.
//
//   npx vite build && npx vite preview --port 4179 &
//   node test/widths.cjs [width of the window, 1400] [sample numbers, comma separated]
const { chromium } = require('playwright');
(async () => {
  const W = Number(process.argv[2] || 1400);
  const b = await chromium.launch(); const page = await b.newPage({ viewport: { width: W, height: 1000 } });
  const errs = []; page.on('pageerror', e => errs.push(String(e).slice(0, 200)));
  await page.goto('http://localhost:4179/'); await page.waitForSelector('select');
  const opts = await page.$$eval('select option', os => os.map(o => [o.value, o.textContent]).filter(o => /^\d+$/.test(o[0])));
  const only = process.argv[3] ? process.argv[3].split(',') : null;
  const bad = []; let n = 0;
  const measure = async () => {
    let last = -1, same = 0, m = null;
    for (let i = 0; i < 60; i++) {
      await page.waitForTimeout(120);
      m = await page.evaluate(() => {
        const fit = document.querySelector('.card .fit'), svg = document.querySelector('.card .chart svg'), t = document.querySelector('table.data');
        const note = [...document.querySelectorAll('.note')].map(x => x.textContent).join('|');
        const label = document.querySelector('.which strong')?.textContent, pos = document.querySelector('.which .quiet')?.textContent;
        if (t) return { table: true, label, pos, w: t.getBoundingClientRect().width, c: t.parentElement.clientWidth, h: 0, note };
        return { label, pos, note, w: svg ? svg.getBoundingClientRect().width : 0, h: svg ? svg.getBoundingClientRect().height : 0, c: fit ? fit.clientWidth : 0 };
      });
      if (m.w && m.w === last) { if (++same >= 3) break; } else same = 0;
      last = m.w;
    }
    return m;
  };
  for (const [v, name] of opts) {
    if (only && !only.includes(String(Number(v) + 1))) continue;
    await page.selectOption('select', v); await page.waitForTimeout(500);
    const total = await page.evaluate(() => Number((document.querySelector('.which .quiet')?.textContent.match(/of (\d+)/) || [0, 1])[1]));
    for (let k = 0; k < total; k++) {
      const m = await measure(); n++;
      const r = m.c ? m.w / m.c : 0;
      if (!m.table && (r < 0.93 || r > 1.01 || m.h > 2600 || /could not/.test(m.note)))
        bad.push(`${name} | ${m.label} | ${Math.round(m.w)}x${Math.round(m.h)} of ${m.c} | ${m.note.slice(0, 80)}`);
      if (k < total - 1) { await (await page.$$('.toggle button'))[1].click(); await page.waitForTimeout(150); }
    }
  }
  console.log('charts', n, 'flagged', bad.length, 'errors', errs.length); console.log(bad.join('\n')); console.log([...new Set(errs)].slice(0, 5).join('\n'));
  await b.close();
})();
