<script lang="ts">
  import type { ImageItem } from '../shared/types';
  import { durationLabel, preview } from './format';
  import { modal } from './modal';
  import VideoPlayer from './VideoPlayer.svelte';

  let {
    item = $bindable(),
    items,
    onsimilar,
  }: {
    item: ImageItem | null;
    items: ImageItem[];
    onsimilar?: (item: ImageItem) => void;
  } = $props();

  function move(direction: number) {
    const position = items.findIndex((other) => other.id === item?.id);
    item = items[position + direction] ?? item;
  }

  function key(event: KeyboardEvent) {
    if (!item) {
      return;
    }
    if (event.key === 'Escape') {
      item = null;
    }
    if (event.target instanceof HTMLVideoElement) {
      return;
    }
    if (event.key === 'ArrowRight') {
      move(1);
    }
    if (event.key === 'ArrowLeft') {
      move(-1);
    }
  }
</script>

<svelte:window onkeydown={key} />

{#if item}
  <div class="viewer-backdrop">
    <dialog
      class="viewer"
      aria-label={item.name}
      {@attach modal(() => (item = null))}
      onclose={() => (item = null)}
    >
      <div class="viewer-top">
        <span>{item.name}</span><button
          aria-label="Close media viewer"
          onclick={() => (item = null)}
        >
          ×
        </button>
      </div>
      <div class="viewer-image">
        <button aria-label="Previous item" onclick={() => move(-1)}>
          ←
        </button>{#if item.mediaType === 'video'}
          {#key item.id}
            <VideoPlayer {item} />
          {/key}
        {:else}<img src={preview(item)} alt={item.name} />{/if}<button
          aria-label="Next item"
          onclick={() => move(1)}
        >
          →
        </button>
      </div>
      <div class="viewer-bottom">
        <span class="truncate">
          {item.path}<small>
            {item.width} × {item.height} preview{item.mediaType === 'video'
              ? ` · ${durationLabel(item.duration)} video`
              : ''}
          </small>
        </span>
        <div>
          <a
            href={`/api/images/${item.id}/original`}
            target="_blank"
            rel="noreferrer"
          >
            Open original ↗
          </a>{#if onsimilar}<button onclick={() => item && onsimilar(item)}>
              ✳ Find similar
            </button>{/if}
        </div>
      </div>
    </dialog>
  </div>
{/if}
