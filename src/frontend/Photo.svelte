<script lang="ts">
  import type { ImageItem } from '../shared/types';
  import { thumbnail, view } from './format';

  let { item }: { item: ImageItem } = $props();
  let phase = $state<'loading' | 'loaded' | 'failed'>('loading');
</script>

<div
  class="photo"
  style:--photo-width={item.width}
  style:--photo-height={item.height}
>
  <img src={thumbnail(item)} alt={item.name} />
  {#if phase !== 'failed'}<img
      class={{ original: true, loaded: phase === 'loaded' }}
      src={view(item)}
      alt=""
      onload={() => (phase = 'loaded')}
      onerror={() => (phase = 'failed')}
    />{:else}<p role="status">
      The original cannot be shown, so this is its small thumbnail.
    </p>{/if}
</div>
