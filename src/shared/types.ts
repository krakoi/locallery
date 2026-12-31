export interface Gallery {
  id: string;
  name: string;
  path: string;
  /** 'missing' cannot be read; 'empty' suddenly holds no media. */
  status: 'ready' | 'missing' | 'empty';
  count: number;
}

export interface ImageItem {
  id: string;
  galleryId: string;
  name: string;
  path: string;
  folderId: string;
  /** Of the original as displayed, not of its thumbnail. */
  width: number;
  height: number;
  mediaType: 'image' | 'video';
  duration: number | null;
  score?: number;
}

export interface Folder {
  id: string;
  name: string;
  path: string;
  parentId: string | null;
  count: number;
}

export interface Page<T> {
  items: T[];
  total: number;
  page: number;
  pageSize: number;
}

export interface SearchRequest {
  galleryId: string;
  folderId?: string;
  query?: string;
  referenceImageId?: string;
}

export interface SearchResult {
  items: ImageItem[];
  total: number;
}

export type MatchKind = 'file' | 'pixels' | 'similar';

/** An image and the content it had when the folders were compared. */
export interface ImageReference {
  id: string;
  hash: string;
}

export interface DuplicateItem extends ImageItem {
  hash: string;
  size: number;
  /** The strongest match on the other side. */
  match: MatchKind;
  /** Images on the other side with an identical file or identical pixels. */
  copies: string[];
}

export interface DuplicateGroup {
  id: string;
  left: DuplicateItem[];
  right: DuplicateItem[];
}

/** Naming the same folder twice finds repeats within it, listed on the left. */
export interface DuplicateRequest {
  leftFolderId: string;
  rightFolderId: string;
  threshold: number;
}

export interface DuplicateResult {
  groups: DuplicateGroup[];
  leftCount: number;
  rightCount: number;
}

export interface TrashItem extends ImageReference {
  /** At least one of these must still exist; empty means none has to. */
  keep: ImageReference[];
}

export interface TrashResult {
  trashed: string[];
  failed: { id: string; path: string; message: string }[];
}

export interface IndexSummary {
  /** Indexed galleries that are not open in this run. */
  galleries: {
    id: string;
    name: string;
    path: string;
    count: number;
    /** Freed by forgetting this gallery alone. */
    bytes: number;
  }[];
  /** Freed only once every one of these galleries is forgotten. */
  shared: { galleryIds: string[]; bytes: number }[];
  unusedBytes: number;
}

export interface Group {
  id: number;
  count: number;
  representatives: ImageItem[];
}

export interface Progress {
  busy: boolean;
  stage:
    | 'starting'
    | 'discovering'
    | 'processing'
    | 'ranking'
    | 'grouping'
    | 'ready'
    | 'stopped'
    | 'error'
    /** Another version made the index; it waits for the user's confirmation. */
    | 'outdated';
  discovered: number;
  processed: number;
  total: number;
  unchanged: number;
  indexed: number;
  skipped: number;
  failed: number;
  rate: number;
  etaSeconds: number | null;
  message: string;
  errors: { path: string; message: string }[];
  /** While outdated: galleries that a rebuild has to leave out for now. */
  unavailable: string[];
  startedAt: number | null;
}

export interface HistoryEntry extends SearchRequest {
  key: string;
  at: number;
}
