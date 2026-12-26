// Opens a page in a browser without a window and waits until its title says done or failed. node run_page.cjs <url> [minutes]
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), p = await b.newPage();
  p.on('console', m => console.log('page:', m.text())); await p.goto(process.argv[2]);
  await p.waitForFunction(() => ['done', 'failed'].includes(document.title), null, { timeout: (process.argv[3] || 25) * 60000 });
  console.log(await p.innerText('#log')); await b.close();
})();
