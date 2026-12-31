import type { ImageItem } from '../shared/types';

const file = (image: ImageItem, kind: string) =>
  `/api/images/${image.id}/${kind}`;
export const thumbnail = (image: ImageItem) => file(image, 'thumbnail');
/** The original, converted if browsers cannot show its format. */
export const view = (image: ImageItem) => file(image, 'view');
export const original = (image: ImageItem) => file(image, 'original');

export function durationLabel(seconds: number | null) {
  if (seconds === null) {
    return 'Video';
  }
  const value = Math.floor(seconds);
  const hours = Math.floor(value / 3600);
  const minutes = Math.floor((value % 3600) / 60);
  const secs = String(value % 60).padStart(2, '0');
  return hours
    ? `${hours}:${String(minutes).padStart(2, '0')}:${secs}`
    : `${minutes}:${secs}`;
}

export function fileSize(bytes: number) {
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let unit = 0;
  while (bytes >= 1000 && unit < units.length - 1) {
    bytes /= 1000;
    unit++;
  }
  return `${bytes.toFixed(unit && bytes < 100 ? 1 : 0)} ${units[unit]}`;
}

export function plural(count: number, noun: string) {
  return `${count.toLocaleString()} ${noun}${count === 1 ? '' : 's'}`;
}
