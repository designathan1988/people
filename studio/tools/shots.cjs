// node shots.cjs jobs.json : jobs = {width,height,shots:[{file,person?,set?,face?,camera?}]}
const { chromium } = require('playwright'), fs = require('fs'), http = require('http'), path = require('path');
const root = path.resolve(process.env.PEOPLE_ROOT || path.join(__dirname, '../..')), kind = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg' };
const server = http.createServer((q, r) => { const f = path.join(root, decodeURIComponent(q.url.split('?')[0])); if (!f.startsWith(root) || !fs.existsSync(f)) { r.writeHead(404); return r.end(); } r.writeHead(200, { 'Content-Type': kind[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(r); });
(async () => {
  const job = JSON.parse(fs.readFileSync(process.argv[2])); await new Promise(r => server.listen(0, '127.0.0.1', r));
  // each browser takes more than a gigabyte: no more than three at once, whoever starts them
  const os = require('os'), slots = path.join(os.tmpdir(), 'people_shots'); fs.mkdirSync(slots, { recursive: true }); let slot = null; while (!slot) { for (let i = 0; i < 3 && !slot; i++) { const f = path.join(slots, 's' + i); try { fs.writeFileSync(f, String(process.pid), { flag: 'wx' }); slot = f; } catch { try { process.kill(+fs.readFileSync(f, 'utf8'), 0); } catch (e) { if (e.code === 'ESRCH') fs.rmSync(f, { force: true }); } } } if (!slot) await new Promise(r => setTimeout(r, 400)); }
  process.on('exit', () => fs.rmSync(slot, { force: true }));
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), p = await b.newPage({ viewport: { width: job.width, height: job.height } });
  p.setDefaultTimeout(600000); p.on('pageerror', e => console.log('error', e.message)); p.on('console', m => { if (m.type() === 'error') console.log(m.text().slice(0, 600)); });
  await p.goto(`http://127.0.0.1:${server.address().port}/studio/shot.html${process.env.CLOTH ? "?" + process.env.CLOTH : ""}#` + encodeURIComponent(JSON.stringify({ width: job.width, height: job.height })));
  await p.waitForFunction(() => document.title !== 'shot'); if (await p.title() === 'failed') { console.log(await p.innerText('#log')); process.exit(1); }
  for (const s of job.shots) { const t = Date.now(); await p.evaluate(async q => { const c = q.set?.clip; if ((await import('/studio/tools/chance.js')).chance(window.studio.person, c)) q.set.clip = 'idle'; return window.shoot(q); }, s); const d = await p.evaluate(() => document.getElementById('view').toDataURL('image/png')); fs.mkdirSync(path.dirname(s.file), { recursive: true }); fs.writeFileSync(s.file, Buffer.from(d.split(',')[1], 'base64')); console.log(s.file, Date.now() - t, 'ms'); }
  await b.close(); server.close();
})().catch(e => { console.error(e); process.exit(1); });
