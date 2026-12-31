import { GlobalRegistrator } from '@happy-dom/global-registrator';
import { plugin } from 'bun';
import { afterAll, afterEach, beforeAll, expect, test } from 'bun:test';
import { compile } from 'svelte/compiler';

const image = (id: string) => ({
  id,
  name: `${id}.png`,
  path: `${id}.png`,
  galleryId: 'one',
  folderId: 'one',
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
const galleries = [
  { id: 'one', name: 'Family', path: '/family', status: 'ready', count: 2 },
  { id: 'two', name: 'Backup', path: '/backup', status: 'ready', count: 2 },
  { id: 'three', name: 'Drive', path: '/drive', status: 'empty', count: 9 },
];
const duplicate = (id: string, match: string, copies: string[] = []) => ({
  ...image(id),
  match,
  copies,
  hash: `hash-${match === 'file' ? 'same' : id}`,
  size: 1000,
});
const comparison = {
  leftCount: 2,
  rightCount: 2,
  groups: [
    {
      id: 'a',
      left: [duplicate('a', 'file', ['c'])],
      right: [duplicate('c', 'file', ['a'])],
    },
    {
      id: 'b',
      left: [duplicate('b', 'similar')],
      right: [duplicate('d', 'similar')],
    },
  ],
};
const responses: Record<string, unknown> = {
  '/api/galleries': galleries,
  '/api/folders': [
    { id: 'one', name: 'Family', path: '', parentId: null, count: 2 },
  ],
  '/api/duplicates': comparison,
  '/api/trash': { trashed: ['c'], failed: [] },
  '/api/rescan': { accepted: true },
  '/api/index': {
    galleries: [
      { id: 'x', name: 'Old', path: '/old', count: 1, bytes: 1000 },
      { id: 'y', name: 'Older', path: '/older', count: 1, bytes: 2000 },
    ],
    shared: [{ galleryIds: ['x', 'y'], bytes: 4000 }],
    unusedBytes: 0,
  },
  '/api/index/cleanup': { galleries: [], shared: [], unusedBytes: 0 },
  '/api/groups': [],
  '/api/images': { items: [image('a'), image('b')], total: 2 },
};

let finishSearch: () => void;
let progress: Record<string, unknown> = ready;
let sendProgress: (next: object) => void;
let requests: { url: string; body?: unknown }[] = [];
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
      sendProgress = (next) => this.onmessage?.({ data: JSON.stringify(next) });
      setTimeout(() => sendProgress(progress));
    }
    close() {}
  } as unknown as typeof EventSource;
  globalThis.fetch = (async (url: string, options?: RequestInit) => {
    const body = options?.body;
    requests.push({ url, body: body && JSON.parse(String(body)) });
    if (url === '/api/search') {
      await new Promise<void>((resolve) => (finishSearch = resolve));
      return Response.json({ items: [image('a')], total: 1 });
    }
    return Response.json(responses[url.split('?')[0]]);
  }) as unknown as typeof fetch;
  svelte = await import('svelte');
});

async function mount(first: Record<string, unknown> = ready) {
  requests = [];
  progress = first;
  localStorage.clear();
  const { default: App } = await import('../src/frontend/App.svelte');
  app = svelte.mount(App, { target: document.body });
}

async function open() {
  await mount();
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

const button = (text: string) => {
  const match = [...document.querySelectorAll('button')].find((element) =>
    element.textContent?.includes(text),
  );
  if (!match) {
    throw new Error(`Missing button ${text}`);
  }
  return match;
};
const sent = (url: string) =>
  requests.filter((request) => request.url === url).map((r) => r.body);

test('switching galleries loads the other gallery and is remembered', async () => {
  await open();
  const select = find<HTMLSelectElement>('.gallery-switcher select');
  expect([...select.options].map((option) => option.disabled)).toEqual([
    false,
    false,
    true,
  ]);
  requests = [];
  select.value = 'two';
  select.dispatchEvent(new Event('change', { bubbles: true }));
  await settle();
  expect(requests.map((request) => request.url)).toContain(
    '/api/images?galleryId=two&page=1&pageSize=96',
  );
  expect(localStorage.getItem('locallery.gallery.v1')).toBe('two');
});

test('a suddenly empty gallery is only cleared on request', async () => {
  await open();
  expect(find('.gallery-notice').textContent).toContain('Drive is unavailable');
  button('really empty').click();
  await settle();
  expect(sent('/api/rescan')).toEqual([
    { galleryId: 'three', confirmEmpty: true },
  ]);
});

test('one folder is compared with itself and listed once', async () => {
  await open();
  button('Duplicates').click();
  await settle();
  button('One folder').click();
  await settle();
  expect(document.querySelectorAll('.compare-form fieldset').length).toBe(1);
  find('.compare-form').dispatchEvent(
    new Event('submit', { bubbles: true, cancelable: true }),
  );
  await settle();
  expect(sent('/api/duplicates')).toEqual([
    { leftFolderId: 'one', rightFolderId: 'one', threshold: 0.98 },
  ]);
  expect(document.querySelectorAll('.duplicate-header > div').length).toBe(1);
});

test('duplicates are selected per column and trashed after confirmation', async () => {
  await open();
  button('Duplicates').click();
  await settle();
  find('.compare-form').dispatchEvent(
    new Event('submit', { bubbles: true, cancelable: true }),
  );
  await settle();
  expect(sent('/api/duplicates')).toEqual([
    { leftFolderId: 'one', rightFolderId: 'two', threshold: 0.98 },
  ]);
  const right = () =>
    find<HTMLButtonElement>('.duplicate-header > div:last-child button');
  const ticked = () =>
    [...document.querySelectorAll('.duplicate.ticked .duplicate-path')].map(
      (element) => element.textContent?.trim(),
    );
  const labels = [];
  for (const expected of [['c.png'], ['c.png', 'd.png'], [], ['c.png']]) {
    labels.push(right().textContent?.trim());
    right().click();
    await settle();
    expect(ticked()).toEqual(expected);
  }
  expect(labels).toEqual([
    'Select identical',
    'Select all',
    'Select none',
    'Select identical',
  ]);
  button('Move to Trash…').click();
  await settle();
  expect(sent('/api/trash')).toEqual([]);
  expect(find('.panel-dialog').textContent).toContain('Move 1 image');
  find('.panel-dialog .danger').click();
  await settle();
  expect(sent('/api/trash')).toEqual([
    {
      items: [
        {
          id: 'c',
          hash: 'hash-same',
          keep: [{ id: 'a', hash: 'hash-same' }],
        },
      ],
    },
  ]);
  expect(document.querySelectorAll('.duplicate-groups > li').length).toBe(1);
  expect(document.querySelector('.selection-bar')).toBeNull();
});

test('index cleanup counts shared data and forgets only chosen galleries', async () => {
  await open();
  button('Clean up index').click();
  await settle();
  const free = () => button('Free ') as HTMLButtonElement;
  expect(free().disabled).toBe(true);
  const boxes = document.querySelectorAll<HTMLInputElement>(
    '.cleanup-list input',
  );
  boxes[0].click();
  await settle();
  expect(free().textContent).toContain('1.0 KB');
  boxes[1].click();
  await settle();
  expect(free().textContent).toContain('7.0 KB');
  boxes[1].click();
  await settle();
  free().click();
  await settle();
  expect(sent('/api/index/cleanup')).toEqual([{ galleryIds: ['x'] }]);
});

test('an outdated index is only rebuilt after the user agrees', async () => {
  await mount({
    ...ready,
    stage: 'outdated',
    unavailable: ['Drive (/mnt/drive)'],
  });
  await Bun.sleep(5);
  await settle();
  expect(find('.rebuild').textContent).toContain('Drive (/mnt/drive)');
  expect((button('Clean up index') as HTMLButtonElement).disabled).toBe(true);
  // Nothing is requested while the question is open.
  expect(requests).toEqual([]);
  button('OK, I understand').click();
  await settle();
  expect(requests.map((request) => request.url)).toEqual(['/api/reindex']);
  sendProgress({ ...ready, busy: true, stage: 'starting' });
  sendProgress(ready);
  await settle();
  expect(document.querySelectorAll('.image-card').length).toBe(2);
});

test('the large view shows the thumbnail until the original has loaded', async () => {
  await open();
  find('.image-open').click();
  await settle();
  const source = (selector: string) =>
    find<HTMLImageElement>(selector).getAttribute('src');
  expect(source('.photo img')).toBe('/api/images/a/thumbnail');
  expect(source('.photo .original')).toBe('/api/images/a/view');
  expect(find('.photo .original').className).not.toContain('loaded');
  find('.photo .original').dispatchEvent(new Event('load'));
  await settle();
  expect(find('.photo .original').className).toContain('loaded');
  // The next photo starts over, and one that cannot be read keeps its thumbnail.
  find('[aria-label="Next item"]').click();
  await settle();
  expect(source('.photo .original')).toBe('/api/images/b/view');
  find('.photo .original').dispatchEvent(new Event('error'));
  await settle();
  expect(document.querySelector('.photo .original')).toBeNull();
  expect(source('.photo img')).toBe('/api/images/b/thumbnail');
  expect(find('.photo').textContent).toContain('original cannot be shown');
});
