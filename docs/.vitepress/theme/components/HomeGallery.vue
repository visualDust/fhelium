<script setup lang="ts">
import { withBase } from 'vitepress'
import { data as apps } from '../../../gallery/gallery.data.mjs'
</script>

<template>
  <div class="home-gallery">
    <a v-for="app in apps" :key="app.id" class="home-gallery-tile no-icon" :href="withBase(`/gallery/${app.id}/`)">
      <img v-if="app.cover" :src="app.cover" alt="" />
      <span class="home-gallery-caption">
        <strong>{{ app.title }}</strong>
        <span class="home-gallery-input" title="Encrypted input"><svg class="home-gallery-lock" viewBox="0 0 16 16" aria-hidden="true"><rect x="3" y="7" width="10" height="7" rx="1.5" fill="currentColor"/><path d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>{{ app.input }}</span>
      </span>
    </a>
  </div>
</template>

<style scoped>
.home-gallery {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 20px 14px;
  margin-top: 24px;
}

.home-gallery-tile {
  display: flex;
  flex-direction: column;
  overflow: hidden;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  background: var(--vp-c-bg-soft);
  color: var(--vp-c-text-1);
  text-decoration: none;
  transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
}

.home-gallery-tile:hover {
  border-color: var(--vp-c-brand-1);
  transform: translateY(-2px);
  box-shadow: 0 8px 18px color-mix(in srgb, var(--vp-c-text-1) 12%, transparent);
}

.home-gallery-tile img {
  display: block;
  width: 100%;
  aspect-ratio: 2 / 1;
  margin: 0;
  object-fit: cover;
}

.home-gallery-caption {
  display: flex;
  flex-direction: column;
  padding: 10px 12px 12px;
  line-height: 1.35;
}

.home-gallery-caption strong {
  font-size: 14px;
  font-weight: 600;
}

.home-gallery-tile:hover strong {
  color: var(--vp-c-brand-1);
}

.home-gallery-caption span {
  color: var(--vp-c-text-2);
  font-size: 12px;
}

.home-gallery-input {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

.home-gallery-lock {
  width: 11px;
  height: 11px;
  flex: none;
}
</style>
