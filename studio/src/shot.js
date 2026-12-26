// Pictures without the panel: the address says what to show. Used by tools/shots.cjs.
import { Studio } from './studio.js';
try { const o = JSON.parse(decodeURIComponent(location.hash.slice(1))), c = document.getElementById('view'); c.width = o.width; c.height = o.height; const s = window.studio = new Studio(c); await s.load(); window.shoot = async q => { await s.shoot(q); return true; }; document.title = 'ready'; } catch (e) { document.getElementById('log').textContent = e.stack || e; document.title = 'failed'; }
