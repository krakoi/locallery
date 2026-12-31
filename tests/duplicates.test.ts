import { expect, test } from 'bun:test';
import {
  comparePaths,
  folderPath,
  filterGroups,
  nextSelection,
  trashPlan,
  withoutImages,
} from '../src/frontend/duplicates';
import type { DuplicateItem, MatchKind } from '../src/shared/types';

const item = (
  id: string,
  match: MatchKind,
  copies: string[] = [],
  hash = match === 'file' ? 'same' : id,
) => ({ id, match, copies, hash, size: 10 }) as DuplicateItem;
const ids = (plan: ReturnType<typeof trashPlan>) =>
  plan.items.map(({ id, keep }) => ({ id, keep: keep.map((k) => k.id) }));
const groups = [
  {
    id: 'a1',
    left: [item('a1', 'file', ['b1']), item('a2', 'similar')],
    right: [item('b1', 'file', ['a1']), item('b2', 'similar')],
  },
  { id: 'a3', left: [item('a3', 'similar')], right: [item('b3', 'similar')] },
];

test('each selected image names the copies that must survive it', () => {
  const plan = trashPlan(groups, new Set(['b1', 'b3']));
  expect(plan.items[0]).toEqual({
    id: 'b1',
    hash: 'same',
    keep: [{ id: 'a1', hash: 'same' }],
  });
  expect(ids(plan)).toEqual([
    { id: 'b1', keep: ['a1'] },
    { id: 'b3', keep: ['a3'] },
  ]);
  expect(plan).toMatchObject({
    bytes: 20,
    similar: 1,
    emptiedGroups: 0,
    lastIdentical: 0,
  });
});

test('selections that leave no copy are counted for the warning', () => {
  const emptied = trashPlan(groups, new Set(['a3', 'b3']));
  expect(ids(emptied)).toEqual([
    { id: 'a3', keep: [] },
    { id: 'b3', keep: [] },
  ]);
  expect(emptied).toMatchObject({
    emptiedGroups: 1,
    lastIdentical: 0,
  });
  // Both identical copies go, while only look-alikes stay.
  const both = trashPlan(groups, new Set(['a1', 'b1']));
  expect(ids(both)).toEqual([
    { id: 'a1', keep: ['a2', 'b2'] },
    { id: 'b1', keep: ['a2', 'b2'] },
  ]);
  expect(both).toMatchObject({
    emptiedGroups: 0,
    lastIdentical: 2,
  });
});

test('a column without identical images starts at select all', () => {
  const step = nextSelection([groups[1]], 'left', new Set());
  expect(step.label).toBe('Select all');
  expect([...step.next]).toEqual(['a3']);
});

test('one folder keeps the first of each identical set', () => {
  const within = [
    {
      id: 'a',
      left: [
        item('a', 'file', ['b', 'c']),
        item('b', 'file', ['a', 'c']),
        item('c', 'pixels', ['a', 'b']),
        item('d', 'file', ['e']),
        item('e', 'file', ['d']),
        item('f', 'similar'),
      ],
      right: [],
    },
  ];
  const extra = nextSelection(within, 'left', new Set(), true);
  expect(extra.label).toBe('Select extra copies');
  expect([...extra.next]).toEqual(['b', 'c', 'e']);
  const plan = trashPlan(within, extra.next);
  expect(ids(plan)).toEqual([
    { id: 'b', keep: ['a'] },
    { id: 'c', keep: ['a'] },
    { id: 'e', keep: ['d'] },
  ]);
  expect(plan).toMatchObject({
    // Only c differs from the copy that stays in more than its path.
    otherMetadata: 1,
    lastIdentical: 0,
    emptiedGroups: 0,
  });
  const all = nextSelection(within, 'left', extra.next, true);
  expect([all.label, all.next.size]).toEqual(['Select all', 6]);
  expect(withoutImages(within, extra.next, true)[0].left.length).toBe(3);
  expect(withoutImages(within, ['a', 'b', 'c', 'd', 'e'], true)).toEqual([]);
});

test('filtering and removal keep only groups that still apply', () => {
  expect(filterGroups(groups, 'file').map((group) => group.id)).toEqual(['a1']);
  expect(filterGroups(groups, 'pixels')).toEqual([]);
  const left = withoutImages(groups, ['b1', 'b3']);
  expect(left.map((group) => group.right.map((i) => i.id))).toEqual([['b2']]);
  // a1 lost its identical copy, so "Select identical" must skip it now.
  expect(left[0].left[0]).toMatchObject({ copies: [], match: 'similar' });
});

test('losing the last byte-identical copy leaves a pixel match', () => {
  const group = {
    id: 'a',
    left: [
      item('a', 'file', ['b', 'c']),
      item('b', 'file', ['a', 'c']),
      item('c', 'pixels', ['a', 'b']),
    ],
    right: [],
  };
  const [left] = withoutImages([group], ['b'], true);
  expect(left.left.map((i) => i.match)).toEqual(['pixels', 'pixels']);
  expect(trashPlan([group], new Set(['a', 'b']))).toMatchObject({
    otherMetadata: 2,
    lastIdentical: 0,
  });
  // A byte-identical copy is promised in preference to a pixel match.
  expect(ids(trashPlan([group], new Set(['a'])))).toEqual([
    { id: 'a', keep: ['b'] },
  ]);
});

/** Mark the parts that differ with brackets. */
const marked = (...paths: string[]) =>
  comparePaths(paths).map((parts) =>
    parts.map(({ text, same }) => (same ? text : `[${text}]`)).join(''),
  );

test('paths show only the words that differ', () => {
  expect(
    marked('A/2017-12-13 - Cat/IMG_1.jpg', 'A/2017-12-23 - Cat/IMG_1.jpg'),
  ).toEqual([
    'A/2017-12-[13] - Cat/IMG_1.jpg',
    'A/2017-12-[23] - Cat/IMG_1.jpg',
  ]);
  // The same folder is faded as a whole.
  expect(marked('A/B/IMG_1.jpg', 'A/B/IMG_2.jpg', 'A/B/IMG_1.jpg')).toEqual([
    'A/B/IMG_[1].jpg',
    'A/B/IMG_[2].jpg',
    'A/B/IMG_[1].jpg',
  ]);
  // Different depths line up from both ends.
  expect(marked('A/x.jpg', 'A/B/C/x.jpg')).toEqual([
    'A/x.jpg',
    'A/[B]/[C]/x.jpg',
  ]);
  expect(marked()).toEqual([]);
});

test('the copied folder path is absolute', () => {
  const at = (path: string, root: string) =>
    folderPath({ ...item('a', 'file'), path, galleryId: 'g' }, [
      { id: 'g', name: 'G', path: root, status: 'ready', count: 1 },
    ]);
  expect(at('A/B/x.jpg', '/pics')).toBe('/pics/A/B');
  expect(at('x.jpg', '/pics')).toBe('/pics');
  expect(at('A/x.jpg', '/')).toBe('/A');
  expect(at('A/B/x.jpg', 'C:\\pics')).toBe('C:\\pics\\A\\B');
});
