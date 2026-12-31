import type { HistoryEntry, SearchRequest } from '../shared/types';

const storageKey = 'locallery.search-history.v2';

export function readHistory(): HistoryEntry[] {
  try {
    const raw = JSON.parse(localStorage.getItem(storageKey) || '[]');
    return Array.isArray(raw)
      ? raw.filter(
          (x) =>
            x &&
            typeof x.key === 'string' &&
            typeof x.galleryId === 'string' &&
            typeof x.at === 'number' &&
            ['query', 'folderId', 'referenceImageId'].every(
              (k) => x[k] === undefined || typeof x[k] === 'string',
            ),
        )
      : [];
  } catch {
    return [];
  }
}

export function remember(
  history: HistoryEntry[],
  request: SearchRequest,
): HistoryEntry[] {
  const entry = {
    ...request,
    key: JSON.stringify([
      request.galleryId,
      request.folderId || '',
      request.query?.trim() || '',
      request.referenceImageId || '',
    ]),
    at: Date.now(),
  };
  const others = history.filter((h) => h.key !== entry.key);
  // Each gallery keeps its own latest 50 searches.
  const oldest = others.filter((h) => h.galleryId === request.galleryId)[49];
  return save([entry, ...others.filter((h) => h !== oldest)]);
}

export function clearHistory(
  history: HistoryEntry[],
  galleryId: string,
): HistoryEntry[] {
  return save(history.filter((h) => h.galleryId !== galleryId));
}

function save(history: HistoryEntry[]) {
  try {
    localStorage.setItem(storageKey, JSON.stringify(history));
  } catch {
    // History remains available in memory when browser storage is unavailable.
  }
  return history;
}
