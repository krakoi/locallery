import { GlobalRegistrator } from '@happy-dom/global-registrator';
import { plugin } from 'bun';
import { afterAll, afterEach, beforeAll, expect, test } from 'bun:test';
import { compile } from 'svelte/compiler';

const image = (id: string) => ({
  id,
  name: `${id}.png`,
  path: `${id}.png`,
  folderId: 'root',
  width: 10,
  height: 10,
  mediaType: 'image',
  duration: null,
  score: 1,
});
const ready = {
  busy: false,
  stage: 'ready',
  message: '',
  failed: 0,
  errors: [],
};
const responses: Record<string, unknown> = {
  '/api/folders': [
    { id: 'root', name: 'Library', path: '', parentId: null, count: 2 },
  ],
  '/api/groups': [],
  '/api/images': { items: [image('a'), image('b')], total: 2 },
};

let finishSearch: () => void;
let app: Record<string, unknown>;
let svelte: typeof import('svelte');
const originalFetch = globalThis.fetch;

async function settle() {
  for (let i = 0; i < 5; i++) {
    await Bun.sleep(0);
    svelte.flushSync();
  }
}

function find<T extends HTMLElement>(selector: string) {
  const element = document.querySelector<T>(selector);
  if (!element) {
    throw new Error(`Missing ${selector}`);
  }
  return element;
}

beforeAll(async () => {
  GlobalRegistrator.register({ url: 'http://localhost:3000/' });
  plugin({
    name: 'svelte',
    setup(build) {
      build.onLoad({ filter: /\.svelte$/ }, async ({ path }) => ({
        contents: compile(await Bun.file(path).text(), {
          filename: path,
          generate: 'client',
        }).js.code,
        loader: 'js',
      }));
    },
  });
  globalThis.EventSource = class {
    onmessage?: (event: { data: string }) => void;
    constructor() {
      setTimeout(() => this.onmessage?.({ data: JSON.stringify(ready) }));
    }
    close() {}
  } as unknown as typeof EventSource;
  globalThis.fetch = (async (url: string) => {
    if (url === '/api/search') {
      await new Promise<void>((resolve) => (finishSearch = resolve));
      return Response.json({ items: [image('a')], total: 1 });
    }
    return Response.json(responses[url.split('?')[0]]);
  }) as unknown as typeof fetch;
  svelte = await import('svelte');
});

async function open() {
  const { default: App } = await import('../src/frontend/App.svelte');
  app = svelte.mount(App, { target: document.body });
  for (let i = 0; i < 100 && !document.querySelector('.image-card'); i++) {
    await Bun.sleep(5);
    svelte.flushSync();
  }
  expect(document.querySelectorAll('.image-card').length).toBe(2);
}

afterEach(async () => {
  await svelte.unmount(app);
  document.body.innerHTML = '';
});

afterAll(async () => {
  await GlobalRegistrator.unregister();
  globalThis.fetch = originalFetch;
});

async function expectIdleGallery() {
  await settle();
  const button = find<HTMLButtonElement>('.searchbox button');
  expect(button.disabled).toBe(false);
  expect(document.querySelectorAll('.image-card').length).toBe(2);
  // The abandoned response must not replace the gallery when it arrives.
  finishSearch();
  await settle();
  expect(document.querySelectorAll('.image-card').length).toBe(2);
}

test('leaving a running search returns to a usable gallery', async () => {
  await open();
  const input = find<HTMLInputElement>('.searchbox input');
  input.value = 'cats';
  input.dispatchEvent(new Event('input', { bubbles: true }));
  find('.searchbox').dispatchEvent(
    new Event('submit', { bubbles: true, cancelable: true }),
  );
  await settle();
  expect(find<HTMLButtonElement>('.searchbox button').disabled).toBe(true);
  find('.back-link').click();
  await expectIdleGallery();
});

test('clearing the reference during a search returns to a usable gallery', async () => {
  await open();
  find('.similar-button').click();
  await settle();
  expect(find<HTMLButtonElement>('.searchbox button').disabled).toBe(true);
  find('.reference-chip button').click();
  await expectIdleGallery();
});

test('clicking outside the viewer closes it, clicking inside does not', async () => {
  await open();
  find('.image-open').click();
  await settle();
  const dialog = find<HTMLDialogElement>('dialog');
  dialog.getBoundingClientRect = () => new DOMRect(100, 100, 200, 200);
  const click = (clientX: number, clientY: number) =>
    dialog.dispatchEvent(
      new MouseEvent('click', { bubbles: true, clientX, clientY }),
    );
  click(150, 150);
  await settle();
  expect(document.querySelector('dialog')).not.toBeNull();
  click(20, 150);
  await settle();
  expect(document.querySelector('dialog')).toBeNull();
});
