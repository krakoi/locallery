import type {
  DuplicateGroup,
  DuplicateItem,
  Gallery,
  ImageItem,
  MatchKind,
  TrashItem,
} from '../shared/types';

export const matchLabels: Record<MatchKind, string> = {
  file: 'Identical file',
  pixels: 'Identical pixels',
  similar: 'Very similar',
};
export const matchHelp: Record<MatchKind, string> = {
  file: 'Every byte is the same, including metadata',
  pixels:
    'The picture is the same; metadata such as date or location may differ',
  similar: 'Looks alike, but may be another shot, size or quality',
};

export type Side = 'left' | 'right';
export type KindFilter = MatchKind | 'all';

const members = (group: DuplicateGroup) => [...group.left, ...group.right];

export function filterGroups(groups: DuplicateGroup[], kind: KindFilter) {
  return kind === 'all'
    ? groups
    : groups.filter((group) =>
        members(group).some((item) => item.match === kind),
      );
}

/** Every identical image except the first listed one of each set. */
function extraCopies(items: DuplicateItem[]) {
  const kept = new Set<string>();
  return items.filter((item) => {
    if (!item.copies.length || item.copies.some((id) => kept.has(id))) {
      return item.copies.length > 0;
    }
    kept.add(item.id);
    return false;
  });
}

/**
 * The column button steps from identical copies to everything to nothing.
 * Within one folder there is no other side, so the first step keeps one copy.
 */
export function nextSelection(
  groups: DuplicateGroup[],
  side: Side,
  selected: ReadonlySet<string>,
  within = false,
) {
  const items = groups.flatMap((group) => group[side]);
  const identical = within
    ? extraCopies(items)
    : items.filter((item) => item.match !== 'similar');
  const every = (list: DuplicateItem[]) =>
    list.every((item) => selected.has(item.id));
  const next = new Set(selected);
  if (items.length && every(items)) {
    items.forEach((item) => next.delete(item.id));
    return { label: 'Select none', next };
  }
  const all = every(identical);
  (all ? items : identical).forEach((item) => next.add(item.id));
  const first = within ? 'Select extra copies' : 'Select identical';
  return { label: all ? 'Select all' : first, next };
}

/**
 * Pair each selected image with the images meant to survive it. The backend
 * refuses to trash an image when none of those can be found any more.
 */
export function trashPlan(
  groups: DuplicateGroup[],
  selected: ReadonlySet<string>,
) {
  const items: TrashItem[] = [];
  let bytes = 0,
    similar = 0,
    emptiedGroups = 0,
    lastIdentical = 0,
    otherMetadata = 0;
  for (const group of groups) {
    const all = members(group);
    const chosen = all.filter((item) => selected.has(item.id));
    const kept = all.filter((item) => !selected.has(item.id));
    if (chosen.length && !kept.length) {
      emptiedGroups++;
    }
    for (const item of chosen) {
      const copies = kept.filter((other) => item.copies.includes(other.id));
      const files = copies.filter((other) => other.hash === item.hash);
      if (kept.length && item.copies.length && !copies.length) {
        lastIdentical++;
      }
      if (copies.length && !files.length) {
        otherMetadata++;
      }
      if (item.match === 'similar') {
        similar++;
      }
      bytes += item.size;
      // Promise the closest copies that stay, not merely any of them.
      const keep = [files, copies, kept].find((list) => list.length) ?? [];
      items.push({
        id: item.id,
        hash: item.hash,
        keep: keep.slice(0, 50).map(({ id, hash }) => ({ id, hash })),
      });
    }
  }
  return {
    items,
    bytes,
    similar,
    emptiedGroups,
    lastIdentical,
    otherMetadata,
  };
}

/** Drop trashed images, and groups with nothing left to match. */
export function withoutImages(
  groups: DuplicateGroup[],
  ids: Iterable<string>,
  within = false,
) {
  const gone = new Set(ids);
  return groups
    .map((group) => {
      const hashes = new Map(
        members(group).map((item) => [item.id, item.hash]),
      );
      const remaining = (items: DuplicateItem[]) =>
        items
          .filter((item) => !gone.has(item.id))
          .map((item) => {
            const copies = item.copies.filter((id) => !gone.has(id));
            if (copies.length === item.copies.length) {
              return item;
            }
            // The label must describe the copies that are left.
            if (!copies.length) {
              return {
                ...item,
                copies,
                match: 'similar' as const,
                score: undefined,
              };
            }
            const file = copies.some((id) => hashes.get(id) === item.hash);
            const match: MatchKind = file ? 'file' : 'pixels';
            return { ...item, copies, match };
          });
      return {
        ...group,
        left: remaining(group.left),
        right: remaining(group.right),
      };
    })
    .filter((group) =>
      within ? group.left.length > 1 : group.left.length && group.right.length,
    );
}

/** Which parts of each list are the same in every list. */
function sharedParts(lists: string[][]) {
  const [first] = lists;
  if (lists.every((list) => list.length === first.length)) {
    const same = first.map((part, i) => lists.every((l) => l[i] === part));
    return lists.map(() => same);
  }
  // Lists of different lengths only line up from their two ends.
  const shortest = Math.min(...lists.map((list) => list.length));
  let start = 0,
    end = 0;
  while (start < shortest && lists.every((l) => l[start] === first[start])) {
    start++;
  }
  while (
    end < shortest - start &&
    lists.every((l) => l.at(-1 - end) === first.at(-1 - end))
  ) {
    end++;
  }
  return lists.map((list) =>
    list.map((_, i) => i < start || i >= list.length - end),
  );
}

export interface PathPart {
  text: string;
  same: boolean;
}

/**
 * Split each path into what all of them share and what sets them apart. Folders
 * line up first, then the words inside the folder and file names that differ.
 */
export function comparePaths(paths: string[]): PathPart[][] {
  if (!paths.length) {
    return [];
  }
  const segments = paths.map((path) => path.split('/'));
  const shared = sharedParts(segments);
  const aligned = segments.every((list) => list.length === segments[0].length);
  const words = segments[0].map((_, i) => {
    if (!aligned || shared[0][i]) {
      return null;
    }
    const names = segments.map(
      (list) => list[i].match(/[\p{L}\p{M}\p{N}]+|[^\p{L}\p{M}\p{N}]+/gu) ?? [],
    );
    return { names, same: sharedParts(names) };
  });
  return segments.map((list, row) => {
    const parts: PathPart[] = [];
    const add = (text: string, same: boolean) => {
      const last = parts.at(-1);
      if (last?.same === same) {
        last.text += text;
      } else {
        parts.push({ text, same });
      }
    };
    list.forEach((segment, i) => {
      if (i) {
        add('/', true);
      }
      const split = aligned ? words[i] : null;
      if (split) {
        split.names[row].forEach((word, j) => add(word, split.same[row][j]));
      } else {
        add(segment, shared[row][i]);
      }
    });
    return parts;
  });
}

/** The absolute path of the folder that holds an image. */
export function folderPath(item: ImageItem, galleries: Gallery[]) {
  const root = galleries.find((g) => g.id === item.galleryId)?.path ?? '';
  const separator = root.includes('\\') && !root.includes('/') ? '\\' : '/';
  const folders = item.path.split('/').slice(0, -1);
  if (!folders.length) {
    return root;
  }
  const base = root.endsWith(separator) ? root : root + separator;
  return base + folders.join(separator);
}
