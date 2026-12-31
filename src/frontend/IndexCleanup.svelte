<script lang="ts">
  import { onMount } from 'svelte';
  import type { IndexSummary } from '../shared/types';
  import { api } from './api';
  import { fileSize, plural } from './format';
  import { modal } from './modal';

  let { onclose }: { onclose: () => void } = $props();

  let summary = $state.raw<IndexSummary | null>(null);
  let chosen = $state<string[]>([]);
  let working = $state(false);
  let done = $state(false);
  let error = $state('');

  let bytes = $derived(
    (summary?.unusedBytes ?? 0) +
      (summary?.galleries ?? [])
        .filter((gallery) => chosen.includes(gallery.id))
        .reduce((sum, gallery) => sum + gallery.bytes, 0) +
      (summary?.shared ?? [])
        .filter((data) => data.galleryIds.every((id) => chosen.includes(id)))
        .reduce((sum, data) => sum + data.bytes, 0),
  );

  async function load(request: Promise<IndexSummary>) {
    working = true;
    error = '';
    try {
      summary = await request;
      chosen = [];
      return true;
    } catch (e) {
      error = (e as Error).message;
      return false;
    } finally {
      working = false;
    }
  }

  async function cleanUp() {
    done = await load(
      api<IndexSummary>('/index/cleanup', { galleryIds: chosen }),
    );
  }

  onMount(() => {
    void load(api<IndexSummary>('/index'));
  });
</script>

<dialog
  class="panel-dialog"
  aria-label="Clean up index"
  {@attach modal(() => onclose())}
  {onclose}
>
  <h2>Clean up index</h2>
  <p>
    This removes only Locallery's own thumbnails and search data. Your photos
    and videos are never touched.
  </p>
  {#if error}<p class="error-message" role="alert">{error}</p>{/if}
  {#if !summary}
    {#if working}<p class="muted">Measuring the index…</p>{/if}
  {:else}
    {#if summary.galleries.length}
      <p>
        These folders are not open in this run. Choose any you no longer need;
        opening one again later analyses it from scratch.
      </p>
      <ul class="cleanup-list">
        {#each summary.galleries as gallery (gallery.id)}
          <li>
            <label>
              <input
                type="checkbox"
                value={gallery.id}
                bind:group={chosen}
                disabled={working}
              /><span>
                <strong>{gallery.name}</strong><small>{gallery.path}</small>
              </span><small>
                {plural(gallery.count, 'file')} · {fileSize(gallery.bytes)}
              </small>
            </label>
          </li>
        {/each}
      </ul>
      {#if summary.shared.length}<p>
          Some data is shared between these folders, and is freed only once you
          choose all that use it.
        </p>{/if}
    {/if}
    <p>
      {done
        ? 'Cleanup finished.'
        : `Data that no photo uses any more: ${fileSize(summary.unusedBytes)}.`}
    </p>
  {/if}
  <div class="dialog-actions">
    <button class="secondary" onclick={onclose}>Close</button>
    <button
      class="primary"
      disabled={working || !summary || (!bytes && !chosen.length)}
      onclick={cleanUp}
    >
      {working && summary ? 'Cleaning up…' : `Free ${fileSize(bytes)}`}
    </button>
  </div>
</dialog>
