<script lang="ts">
  import { untrack } from 'svelte';
  import type {
    DuplicateGroup,
    DuplicateItem,
    DuplicateRequest,
    DuplicateResult,
    Folder,
    Gallery,
    ImageItem,
    TrashResult,
  } from '../shared/types';
  import { api } from './api';
  import {
    comparePaths,
    filterGroups,
    folderPath,
    matchHelp,
    matchLabels,
    nextSelection,
    trashPlan,
    withoutImages,
    type KindFilter,
    type Side,
  } from './duplicates';
  import { fileSize, plural, preview } from './format';
  import { modal } from './modal';
  import Viewer from './Viewer.svelte';

  let {
    galleries,
    galleryId,
    ontrash,
  }: {
    galleries: Gallery[];
    galleryId: string;
    ontrash: () => Promise<void>;
  } = $props();

  const thresholdKey = 'locallery.duplicate-threshold.v1';
  const sides: Side[] = ['left', 'right'];
  const filters: KindFilter[] = ['all', 'file', 'pixels', 'similar'];

  // Each side starts on a whole gallery; a gallery's ID is its root folder ID.
  let choice = $state(
    untrack(() => {
      const other =
        galleries.find((g) => g.status === 'ready' && g.id !== galleryId)?.id ??
        galleryId;
      return {
        left: { gallery: galleryId, folder: galleryId },
        right: { gallery: other, folder: other },
      };
    }),
  );
  let oneFolder = $state(untrack(() => galleries.length === 1));
  let within = $derived(
    oneFolder || choice.left.folder === choice.right.folder,
  );
  let columns = $derived<Side[]>(within ? ['left'] : sides);
  let folders = $state.raw<Record<string, Folder[]>>({});
  let threshold = $state(savedThreshold());

  let result = $state.raw<DuplicateResult | null>(null);
  let filter = $state<KindFilter>('all');
  let selected = $state.raw<ReadonlySet<string>>(new Set());
  let comparing = $state(false);
  let confirming = $state(false);
  let trashing = $state(false);
  let error = $state('');
  let outcome = $state.raw<TrashResult | null>(null);
  let viewer = $state.raw<ImageItem | null>(null);
  let viewerItems = $state.raw<ImageItem[]>([]);
  let copied = $state.raw<{ key: string; ok: boolean } | null>(null);
  let copiedTimer: ReturnType<typeof setTimeout> | undefined;
  let version = 0;

  let groups = $derived(filterGroups(result?.groups ?? [], filter));
  let steps = $derived({
    left: nextSelection(groups, 'left', selected, within),
    right: nextSelection(groups, 'right', selected),
  });
  let plan = $derived(trashPlan(groups, selected));

  function savedThreshold() {
    try {
      const value = Number(localStorage.getItem(thresholdKey));
      return value >= 0.9 && value <= 1 ? value : 0.98;
    } catch {
      return 0.98;
    }
  }

  async function copyFolder(item: DuplicateItem, key: string) {
    let ok = true;
    try {
      await navigator.clipboard.writeText(folderPath(item, galleries));
    } catch {
      ok = false;
    }
    clearTimeout(copiedTimer);
    copied = { key, ok };
    copiedTimer = setTimeout(() => (copied = null), 2000);
  }

  $effect(() => () => clearTimeout(copiedTimer));

  /** Path parts by column, compared across the whole group. */
  function groupPaths(group: DuplicateGroup) {
    const paths = [...group.left, ...group.right].map((item) => item.path);
    const parts = comparePaths(paths);
    return {
      left: parts.slice(0, group.left.length),
      right: parts.slice(group.left.length),
    };
  }

  async function loadFolders(id: string) {
    try {
      const list = await api<Folder[]>(`/folders?galleryId=${id}`);
      folders = { ...folders, [id]: list };
    } catch (e) {
      error = (e as Error).message;
    }
  }

  $effect(() => {
    for (const id of new Set([choice.left.gallery, choice.right.gallery])) {
      if (!untrack(() => folders[id])) {
        void loadFolders(id);
      }
    }
  });

  function clearResult() {
    version++;
    comparing = false;
    result = null;
    outcome = null;
    selected = new Set();
    error = '';
  }

  function changeScope(next: boolean) {
    oneFolder = next;
    clearResult();
  }

  function swap() {
    choice = { left: choice.right, right: choice.left };
    clearResult();
  }

  async function compare() {
    clearResult();
    const current = version;
    comparing = true;
    const request: DuplicateRequest = {
      leftFolderId: choice.left.folder,
      rightFolderId: within ? choice.left.folder : choice.right.folder,
      threshold,
    };
    try {
      const next = await api<DuplicateResult>('/duplicates', request);
      if (current === version) {
        result = next;
      }
    } catch (e) {
      if (current === version) {
        error = (e as Error).message;
      }
    } finally {
      if (current === version) {
        comparing = false;
      }
    }
  }

  function changeThreshold() {
    try {
      localStorage.setItem(thresholdKey, String(threshold));
    } catch {
      // Keep the current setting even when browser storage is unavailable.
    }
    if (result || comparing) {
      void compare();
    }
  }

  function changeFilter(next: KindFilter) {
    filter = next;
    // Never leave an image ticked where the user cannot see it.
    const visible = new Set(
      groups.flatMap((g) => [...g.left, ...g.right]).map((item) => item.id),
    );
    selected = new Set([...selected].filter((id) => visible.has(id)));
  }

  function toggle(id: string) {
    selected = new Set(
      selected.has(id)
        ? [...selected].filter((other) => other !== id)
        : [...selected, id],
    );
  }

  function open(group: DuplicateGroup, item: DuplicateItem) {
    viewerItems = [...group.left, ...group.right];
    viewer = item;
  }

  async function trash() {
    trashing = true;
    error = '';
    outcome = null;
    try {
      const response = await api<TrashResult>('/trash', { items: plan.items });
      outcome = response;
      if (result) {
        result = {
          ...result,
          groups: withoutImages(result.groups, response.trashed, within),
        };
      }
      // Keep only what could not be moved selected, if it is still listed.
      selected = new Set(response.failed.map((failure) => failure.id));
      changeFilter(filter);
      await ontrash();
    } catch (e) {
      error = (e as Error).message;
    } finally {
      trashing = false;
      confirming = false;
    }
  }
</script>

<div class="page-heading">
  <div>
    <div class="eyebrow">ONE OF EACH IS PLENTY</div>
    <h1>Find duplicates</h1>
    <p>
      {oneFolder
        ? 'Find repeated images within one folder and its subfolders.'
        : 'Compare the images of two folders, including their subfolders.'}
    </p>
  </div>
  <div class="view-toggle" role="group" aria-label="Where to look">
    {#each [true, false] as one (one)}
      <button
        class={{ chosen: oneFolder === one }}
        aria-pressed={oneFolder === one}
        disabled={comparing || trashing}
        onclick={() => changeScope(one)}
      >
        {one ? 'One folder' : 'Two folders'}
      </button>
    {/each}
  </div>
</div>

<form
  class={{ 'compare-form': true, 'one-folder': oneFolder }}
  onsubmit={(event) => {
    event.preventDefault();
    void compare();
  }}
>
  {#each oneFolder ? sides.slice(0, 1) : sides as side (side)}
    <fieldset disabled={comparing || trashing}>
      <legend>
        {oneFolder
          ? 'Folder'
          : side === 'left'
            ? 'Left folder'
            : 'Right folder'}
      </legend>
      {#if galleries.length > 1}
        <select
          aria-label={`Gallery on the ${side}`}
          bind:value={choice[side].gallery}
          onchange={() => {
            choice[side].folder = choice[side].gallery;
            clearResult();
          }}
        >
          {#each galleries as gallery (gallery.id)}
            <option value={gallery.id} disabled={gallery.status !== 'ready'}>
              {gallery.name}{gallery.status === 'ready' ? '' : ' (unavailable)'}
            </option>
          {/each}
        </select>
      {/if}
      <select
        aria-label={`Folder on the ${side}`}
        bind:value={choice[side].folder}
        onchange={clearResult}
      >
        {#each folders[choice[side].gallery] ?? [] as folder (folder.id)}
          <option value={folder.id}>{folder.path || 'All folders'}</option>
        {:else}
          <option value={choice[side].folder}>All folders</option>
        {/each}
      </select>
    </fieldset>
    {#if side === 'left' && !oneFolder}
      <button
        type="button"
        class="secondary swap"
        aria-label="Swap folders"
        title="Swap folders"
        disabled={comparing || trashing}
        onclick={swap}
      >
        ⇄
      </button>
    {/if}
  {/each}
  <button class="primary" disabled={comparing || trashing}>
    {comparing ? 'Comparing…' : oneFolder ? 'Find duplicates' : 'Compare'}
  </button>
</form>

<div class="compare-options">
  <label class="duplicate-threshold">
    <span>Similarity needed <output>{threshold.toFixed(3)}</output></span>
    <input
      type="range"
      min="0.9"
      max="1"
      step="0.005"
      disabled={trashing}
      bind:value={threshold}
      onchange={changeThreshold}
    />
    <small>Lower finds more edited copies, but also more look-alikes.</small>
  </label>
  {#if result}
    <div class="view-toggle" role="group" aria-label="Filter by match">
      {#each filters as kind (kind)}
        <button
          class={{ chosen: filter === kind }}
          aria-pressed={filter === kind}
          title={kind === 'all' ? undefined : matchHelp[kind]}
          disabled={trashing}
          onclick={() => changeFilter(kind)}
        >
          {kind === 'all' ? 'All' : matchLabels[kind]}
        </button>
      {/each}
    </div>
  {/if}
</div>

{#if error}<div class="error-message" role="alert">{error}</div>{/if}
{#if outcome}
  <div class={outcome.failed.length ? 'error-message' : 'notice'} role="status">
    Moved {plural(outcome.trashed.length, 'image')} to the Trash.
    {#if outcome.failed.length}
      {plural(outcome.failed.length, 'image')} stayed in place:
      {#each outcome.failed as failure (failure.id)}
        <p><b>{failure.path}</b> {failure.message}</p>
      {/each}
    {/if}
  </div>
{/if}

{#if comparing}
  <div class="empty loading">
    <span>✳</span>
    <p>Comparing images…</p>
  </div>
{:else if result && !groups.length}
  <div class="empty">
    <span>▧</span>
    <h2>No duplicates here.</h2>
    <p>
      {filter === 'all'
        ? `Compared ${plural(result.leftCount, 'image')}${within ? '' : ` with ${plural(result.rightCount, 'image')}`}. Lower the similarity to look for edited copies.`
        : 'Choose another match type to see the rest.'}
    </p>
  </div>
{:else if result}
  <div class={['duplicate-header', !within && 'duplicate-columns']}>
    {#each columns as side (side)}
      <div>
        <span>
          {within ? '' : side === 'left' ? 'Left · ' : 'Right · '}{plural(
            groups.reduce((sum, group) => sum + group[side].length, 0),
            'image',
          )}
        </span><button
          class="secondary"
          disabled={trashing}
          onclick={() => (selected = steps[side].next)}
        >
          {steps[side].label}
        </button>
      </div>
    {/each}
  </div>
  <ul class="duplicate-groups" aria-label="Matching images">
    {#each groups as group (group.id)}
      {const paths = $derived(groupPaths(group))}
      <li class={within ? 'duplicate-single' : 'duplicate-columns'}>
        {#each columns as side (side)}
          <div>
            {#each group[side] as item, index (item.id)}
              {const key = $derived(`${side}-${item.id}`)}
              <div class={{ duplicate: true, ticked: selected.has(item.id) }}>
                <button
                  class="duplicate-image"
                  aria-label={`View ${item.path}`}
                  onclick={() => open(group, item)}
                >
                  <img src={preview(item)} alt="" loading="lazy" />
                </button>
                <div class="duplicate-details">
                  <input
                    id={`select-${key}`}
                    type="checkbox"
                    aria-label={`Select ${item.path}${within ? '' : ` on the ${side}`}`}
                    checked={selected.has(item.id)}
                    disabled={trashing}
                    onchange={() => toggle(item.id)}
                  />
                  <div>
                    <button
                      class="duplicate-path"
                      aria-label={`Copy folder path of ${item.path}`}
                      title={`Copy folder path: ${folderPath(item, galleries)}`}
                      onclick={() => copyFolder(item, key)}
                    >
                      {#each paths[side][index] as part, i (i)}<span
                          class={{ same: part.same }}
                        >
                          {part.text}
                        </span>{/each}<svg
                        viewBox="0 0 16 16"
                        aria-hidden="true"
                      >
                        {#if copied?.key === key && copied.ok}
                          <path d="m3 8.5 3.5 3.5L13 4.5" />
                        {:else}
                          <rect x="5.5" y="5.5" width="8" height="8" rx="1.5" />
                          <path
                            d="M10.5 5.5V4A1.5 1.5 0 0 0 9 2.5H4A1.5 1.5 0 0 0 2.5 4v5A1.5 1.5 0 0 0 4 10.5h1.5"
                          />
                        {/if}
                      </svg>
                    </button>
                    <span class="copy-status" role="status">
                      {copied?.key === key
                        ? copied.ok
                          ? 'Folder path copied'
                          : 'Could not copy'
                        : ''}
                    </span>
                    <label for={`select-${key}`}>
                      <small>
                        {item.originalWidth
                          ? `${item.originalWidth} × ${item.originalHeight} · `
                          : ''}{fileSize(item.size)}
                      </small>
                      <small
                        class={`match match-${item.match}`}
                        title={matchHelp[item.match]}
                      >
                        {matchLabels[item.match]}{item.match === 'similar' &&
                        item.score !== undefined
                          ? ` · ${item.score.toFixed(3)}`
                          : item.match === 'pixels'
                            ? ' · metadata may differ'
                            : ''}
                      </small>
                    </label>
                  </div>
                </div>
              </div>
            {/each}
          </div>
        {/each}
      </li>
    {/each}
  </ul>
{/if}

{#if plan.items.length}
  <div class="selection-bar">
    <span>
      <strong>{plural(plan.items.length, 'image')}</strong> selected · {fileSize(
        plan.bytes,
      )}
    </span>
    <button
      class="secondary"
      disabled={trashing}
      onclick={() => (selected = new Set())}
    >
      Clear
    </button>
    <button
      class="danger"
      disabled={trashing}
      onclick={() => (confirming = true)}
    >
      Move to Trash…
    </button>
  </div>
{/if}

{#if confirming}
  <dialog
    class="panel-dialog"
    aria-label="Confirm moving images to the Trash"
    {@attach modal(() => (confirming = trashing))}
    onclose={() => (confirming = false)}
  >
    <h2>Move {plural(plan.items.length, 'image')} to the Trash?</h2>
    <p>
      {fileSize(plan.bytes)} in total. You can restore the files from your system
      Trash.
    </p>
    {#if plan.emptiedGroups}
      <p class="error-message">
        <b>No copy will remain in {plural(plan.emptiedGroups, 'group')}.</b> Every
        matching image there is selected.
      </p>
    {/if}
    {#if plan.lastIdentical}
      <p class="error-message">
        <b>
          {plural(plan.lastIdentical, 'image')} will lose every identical copy.
        </b> Only similar images remain in those groups.
      </p>
    {/if}
    {#if plan.otherMetadata}
      <p>
        <b>{plural(plan.otherMetadata, 'selected image')}</b>
        may hold a different date, location or other metadata than the copy you keep.
      </p>
    {/if}
    {#if plan.similar}
      <p>
        <b>{plural(plan.similar, 'selected image')}</b>
        {plan.similar === 1 ? 'is' : 'are'} only very similar, and could be a different
        shot or a better version.
      </p>
    {/if}
    <div class="dialog-actions">
      <button
        class="secondary"
        disabled={trashing}
        onclick={() => (confirming = false)}
      >
        Cancel
      </button>
      <button class="danger" disabled={trashing} onclick={trash}>
        {trashing ? 'Moving…' : 'Move to Trash'}
      </button>
    </div>
  </dialog>
{/if}

<Viewer bind:item={viewer} items={viewerItems} />
