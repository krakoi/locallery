---
name: verify-ui
description: Check Locallery's UI in a real browser against the real backend. Use after changing src/frontend or an API the UI calls, when adding a UI feature, or when asked to smoke-test, screenshot or try the app.
---

# Verify the UI

Run a scratch Locallery on port 3100 and drive it with `betterwright` (Playwright JavaScript, page kept open between calls). Never test against the user's own instance (port 3000), index or `~/.locallery`.

Run the server and `betterwright` outside any command sandbox. Inside one, the GPU is hidden (`nvidia-smi` blames the driver) and later commands can't reach the server.

## 1. Start

From the repository root:

```bash
R=$PWD; S=$R/.test-artifacts/verify-ui; mkdir -p $S/home $S/cwd
curl -s 127.0.0.1:3100/api/status && { echo "port 3100 in use"; exit 1; }
printf 'server:\n  port: 3100\nvideo:\n  enabled: true\n' > $S/home/config.yml
bun run build
cd $S/cwd
LOCALLERY_HOME=$S/home HF_HUB_OFFLINE=1 setsid nohup bun $R/scripts/start.ts --library $R/test/media > $S/log 2>&1 < /dev/null &
echo $! > $S/pid
for i in $(seq 90); do curl -s 127.0.0.1:3100/api/status | grep '"busy":false' && break; sleep 1; done
```

- Expect `"stage":"ready"` and `"failed":0`; otherwise read `$S/log`. The index is reused on later starts.
- `test/media` holds ten CC0 photos (two cats, two soups, two beaches, a city at night, a train, a bicycle, a sunflower) in three subfolders, plus a cat video. Screenshots of it are safe to share.
- `"stage":"outdated"` means that the index is from another version: confirm the notice in the browser.
- After frontend edits: `bun run build`, then `page.reload()`. After backend edits: restart.

## 2. Drive

Adapt this to the change; test the changed behavior first, then its neighbors.

```bash
betterwright run --profile locallery-ui --no-auto-ui - <<'E'
const errors = [];
page.on('pageerror', e => errors.push(e.message));
page.on('console', m => m.type() === 'error' && errors.push(m.text()));
const settled = () => page.locator('.empty.loading').waitFor({state: 'detached'});
await page.setViewportSize({width: 1280, height: 900});
await page.goto('http://127.0.0.1:3100');
await page.evaluate(() => localStorage.clear());
await page.reload();
await page.locator('.image-card').first().waitFor();
await page.getByLabel('Search media').fill('a bowl of soup');
await page.getByRole('button', {name: 'Search', exact: true}).click();
await page.getByText('CLOSEST MATCHES').waitFor();
await settled();
// Expect both soups first.
const top = (await page.locator('.image-caption strong').allTextContents()).slice(0, 3);
await page.locator('.image-open').first().click();
await page.getByRole('dialog').waitFor();
await screenshot({name: 'viewer'});
await page.keyboard.press('Escape');
await page.getByRole('dialog').waitFor({state: 'detached'});
await page.waitForTimeout(300);
const failed = await page.evaluate(() => performance.getEntriesByType('resource')
  .filter(r => r.responseStatus >= 400).map(r => `${r.responseStatus} ${r.name}`));
return {top, errors, failed};
E
```

- Read `ok` in the JSON: a failed snippet still exits 0.
- The browser profile keeps the strictness slider and search history between runs, so start clean as above. A slider left on a strict level makes later searches look empty.
- Listeners last for one call, so register them in every call. `page.on('response')` is not allowed; use the `failed` query, after the short wait.
- Use real clicks and keys, not `evaluate(() => el.click())`, which also works on covered elements.
- Return short values. Use `snapshot({interactive: true})` only when you don't know the structure.
- Look at the screenshots (paths are in `artifacts`). For layout changes, also check 390×844.

## 3. Stop

```bash
S=$PWD/.test-artifacts/verify-ui; kill $(cat $S/pid); grep -c Traceback $S/log
betterwright close default --profile locallery-ui
```

Stop only what you started.

## 4. Finish

These checks are one-offs. Cover behavior worth keeping in `tests/app.test.ts`, then run `bun run check`, `bun run lint` and `bun run test`. Report what you checked and what you didn't.
