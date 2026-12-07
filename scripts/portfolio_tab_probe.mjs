/* Portfolio Intelligence tab probe.
 *
 * Loads the SHIPPED public/index.html into jsdom, serves /api/*.json off disk,
 * switches to the Portfolio tab, and reports what actually rendered: how many
 * rows landed in the holdings table, how many summary cards, whether the
 * circuit-breaker banner has content, and any console error or uncaught
 * exception raised along the way.
 *
 * This exercises the real shipped bundle, not a re-implementation.
 *
 * Usage: node scripts/portfolio_tab_probe.mjs
 * Exit 0 = tab rendered with content, 1 = problems found.
 */
import { readFileSync, existsSync } from 'node:fs';
import { JSDOM, VirtualConsole } from 'jsdom';
import path from 'node:path';

const ROOT = path.resolve('.');
const PUBLIC = path.join(ROOT, 'public');
const HTML_PATH = path.join(PUBLIC, 'index.html');

if (!existsSync(HTML_PATH)) {
    console.error('public/index.html not found — run scripts/build_firebase_public.py first');
    process.exit(2);
}

const consoleErrors = [];
const uncaught = [];
const vc = new VirtualConsole();
vc.on('jsdomError', (e) => {
    // jsdom has no canvas implementation. The page draws charts with a 2d
    // context, so a getContext() call always throws here. That is an artefact
    // of the headless harness, not a page defect, and the shipped page's own
    // page-load self-check treats it as non-fatal too.
    const msg = String(e.message || e);
    if (msg.includes('getContext') && msg.includes('canvas')) {
        console.log('  (ignoring known jsdom canvas limitation)');
        return;
    }
    uncaught.push('jsdomError: ' + msg);
});
vc.on('error', (...a) => consoleErrors.push(a.map(String).join(' ')));

const html = readFileSync(HTML_PATH, 'utf8');
const dom = new JSDOM(html, {
    runScripts: 'dangerously',
    pretendToBeVisual: true,
    url: 'https://market-intelligence-terminal.web.app/',
    virtualConsole: vc,
    beforeParse(window) {
        window.fetch = async (input) => {
            const url = String(typeof input === 'string' ? input : input.url);
            let p = url.replace(/^https?:\/\/[^/]+/, '');
            p = p.split('?')[0];
            if (p.startsWith('/api/')) {
                let file = path.join(PUBLIC, p);
                if (existsSync(file) && !file.endsWith('.json')) {
                    const withJson = file + '.json';
                    if (existsSync(withJson)) file = withJson;
                }
                if (existsSync(file)) {
                    const body = readFileSync(file);
                    return { ok: true, status: 200, json: async () => JSON.parse(body), text: async () => body.toString() };
                }
                return { ok: false, status: 404, json: async () => ({}), text: async () => '' };
            }
            return { ok: false, status: 404, json: async () => ({}), text: async () => '' };
        };
    }
});

const w = dom.window;
const d = w.document;

async function settle(ms) { return new Promise((r) => setTimeout(r, ms)); }

await settle(1500);

// Switch to the Portfolio tab through the page's own function.
const tabBtn = d.querySelector('[data-tab="portfolio"]');
if (tabBtn) {
    tabBtn.click();
    await settle(2500);
}

const rows = d.querySelectorAll('#portfolioHoldingsTableBody tr');
const cards = d.querySelectorAll('#portfolioSummaryCards > div');
const banner = d.getElementById('portfolioCircuitBreakersBanner');
const clusters = d.getElementById('portfolioClustersContainer');
const fxText = d.body.textContent.includes('FX Exposure');
const stressText = d.body.textContent.includes('Stress Replay');

const firstRow = rows.length ? rows[0].textContent.replace(/\s+/g, ' ').trim().slice(0, 160) : '(none)';

// FX provenance: the badge must state the rate AND the date it was observed.
const fxBadge = d.getElementById('portfolioFxBadge');
const fxBadgeText = fxBadge ? fxBadge.textContent.replace(/\s+/g, ' ').trim() : '(element missing)';
const fxContainer = d.getElementById('portfolioFxContainer');
const fxContainerText = fxContainer ? fxContainer.textContent.replace(/\s+/g, ' ').trim() : '(element missing)';

console.log('--- PORTFOLIO TAB PROBE (shipped public/index.html) ---');
console.log('  holdings table rows :', rows.length);
console.log('  summary cards        :', cards.length);
console.log('  circuit breaker ban  :', banner ? banner.textContent.replace(/\s+/g, ' ').trim().slice(0, 110) : '(element missing)');
console.log('  clusters container   :', clusters ? (clusters.textContent.replace(/\s+/g, ' ').trim().slice(0, 110) || '(empty)') : '(element missing)');
console.log('  FX section present   :', fxText);
console.log('  stress section present:', stressText);
console.log('  first row text       :', firstRow);
console.log('  FX badge             :', fxBadgeText);
console.log('  FX provenance block  :', fxContainerText.slice(0, 190));
console.log('  console errors       :', consoleErrors.length);
consoleErrors.slice(0, 8).forEach((e) => console.log('     !', e.slice(0, 200)));
console.log('  uncaught exceptions  :', uncaught.length);
uncaught.slice(0, 8).forEach((e) => console.log('     !', String(e).slice(0, 200)));

const problems = [];
if (rows.length === 0) problems.push('holdings table rendered no rows');
if (cards.length === 0) problems.push('summary cards rendered none');
if (!banner || banner.textContent.trim() === '') problems.push('circuit-breaker banner is empty');
if (!clusters || clusters.textContent.trim() === '') problems.push('correlation clusters container is empty');
if (!fxText) problems.push('FX exposure section not rendered');
if (!stressText) problems.push('stress replay section not rendered');
// The badge must carry an observation date, not just a rate.
if (!/\d{4}-\d{2}-\d{2}/.test(fxBadgeText)) problems.push('FX badge does not state an observation date');
if (!/Observed\s+\d{4}-\d{2}-\d{2}/.test(fxContainerText)) problems.push('FX panel does not state the observation date');
if (/Live FX/.test(fxBadgeText)) problems.push('FX badge still claims a live rate without qualification');
if (consoleErrors.length) problems.push(`${consoleErrors.length} console error(s)`);
if (uncaught.length) problems.push(`${uncaught.length} uncaught exception(s)`);

if (problems.length) {
    console.log('\n  RESULT: PROBLEMS');
    problems.forEach((p) => console.log('    -', p));
    process.exit(1);
}
console.log('\n  RESULT: PASS — portfolio tab renders with live content.');
process.exit(0);
