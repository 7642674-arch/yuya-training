// Plays timeline.json into the page frame by frame and saves the canvas.
// usage: node capture.js <url of web/index.html> <out dir> [first] [last]
// The page's animation clock is driven from here, so the video runs at an
// even 30 fps however slow the renderer is.
const {chromium} = require('playwright');
const fs = require('fs');
const [url, out, first = 0, last = 1e9] = process.argv.slice(2);
const TL = JSON.parse(fs.readFileSync(__dirname + '/timeline.json'));
const HOOK = `window.__dbg={st,cam,LAMPS,setOn,setOrb:(u,v,d)=>{orbP=fromScreen(u,v,d)}};\n/* ---------- loop ---------- */`;
(async () => {
  fs.mkdirSync(out, {recursive: true});
  const b = await chromium.launch({args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']});
  const p = await b.newPage({viewport: {width: 1920, height: 1200}, deviceScaleFactor: 1});
  const errs = []; p.on('pageerror', e => errs.push(e.message));
  await p.route('**/index.html', async r => {
    const res = await r.fetch(); let s = await res.text();
    s = s.replace('<head>', '<head><script>window.__cbs=[];window.requestAnimationFrame=f=>{window.__cbs.push(f);return 1};</script>');
    s = s.replace('/* ---------- loop ---------- */', HOOK);
    r.fulfill({response: res, body: s, headers: {...res.headers(), 'content-type': 'text/html'}});
  });
  await p.goto(url);
  await p.waitForFunction(() => window.__cbs && window.__cbs.length > 0 && window.__dbg, null, {timeout: 900000});
  await p.evaluate(() => {const cv = document.getElementById('cv'); cv.style.width = '1920px'; cv.style.height = '1080px';});
  const base = await p.evaluate(() => performance.now());
  const t0 = Date.now();
  // warm up so lamp fades and rain settle into the first frame's state
  for (let i = Math.max(0, +first - 20); i <= Math.min(+last, TL.frames.length - 1); i++) {
    const F = TL.frames[i];
    const url = await p.evaluate(({F, ms, grab}) => {
      const d = window.__dbg, st = d.st;
      F.lamps.forEach((on, j) => d.setOn(j, on));
      st.ra = F.ra; st.oi = F.oi; st.od = F.od; st.orb = F.orb; st.drift = F.drift; st.orbCol = F.orbCol; st.mode = F.mode;
      if (F.orb) d.setOrb(F.orbUV[0], F.orbUV[1], F.od);
      Object.assign(d.cam, F.cam, {vx: 0, vy: 0, vz: 0}); st.auto = false;
      const c = window.__cbs; window.__cbs = []; c.forEach(f => f(ms));
      return grab ? document.getElementById('cv').toDataURL('image/jpeg', .94) : null;
    }, {F, ms: base + i * 1000 / TL.fps, grab: i >= +first});
    if (url) fs.writeFileSync(`${out}/f${String(i).padStart(4, '0')}.jpg`, Buffer.from(url.split(',')[1], 'base64'));
    if (i % 30 === 0) console.log(i, ((Date.now() - t0) / 1000).toFixed(0) + 's');
  }
  console.log('done', JSON.stringify(errs));
  await b.close();
})();
