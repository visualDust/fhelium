<script setup lang="ts">
import { withBase } from 'vitepress'
import { data as apps } from '../../../gallery/gallery.data.mjs'
</script>

<template>
  <div class="gallery-grid">
    <article v-for="app in apps" :key="app.id" class="gallery-card">
      <div class="gallery-cover">
        <img v-if="app.cover" :src="app.cover" alt="" />
      </div>
      <div class="gallery-body">
        <h2>
          <a class="gallery-open" :href="withBase(`/gallery/${app.id}/`)">{{ app.title }}</a>
        </h2>
        <div class="gallery-tags">
          <span class="gallery-input" title="Encrypted input"><svg class="gallery-lock" viewBox="0 0 16 16" aria-hidden="true"><rect x="3" y="7" width="10" height="7" rx="1.5" fill="currentColor"/><path d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>{{ app.input }}</span>
          <span v-if="app.note" class="gallery-note">{{ app.note }}</span>
        </div>
        <dl class="gallery-metrics">
          <div v-for="metric in app.performance" :key="metric.key">
            <dt>
              {{ metric.key }}
              <template v-if="metric.description">
                <span class="gallery-help" tabindex="0" :aria-label="metric.description">?</span>
                <span class="gallery-tip" role="tooltip">{{ metric.description }}</span>
              </template>
            </dt>
            <dd>{{ metric.value }}</dd>
          </div>
        </dl>
        <p class="gallery-hardware">
          <span>{{ app.hardware }}</span>
          <span>FHElium {{ app.fhelium }}</span>
        </p>
        <div class="gallery-footer">
          <div class="gallery-contributors">
            <a
              v-for="person in app.contributors"
              :key="person.url"
              class="no-icon"
              :href="person.url"
              target="_blank"
              rel="noopener noreferrer"
            >
              <img v-if="person.avatar" :src="person.avatar" alt="" />
              <span v-else class="gallery-initial">{{ person.name.charAt(0) }}</span>
              {{ person.name }}
            </a>
          </div>
          <a class="gallery-source no-icon" :href="app.source" target="_blank" rel="noopener noreferrer">Source</a>
        </div>
      </div>
    </article>
  </div>
</template>

<style scoped>
.gallery-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
  gap: 20px;
  margin-top: 28px;
}

.gallery-card {
  position: relative;
  display: flex;
  flex-direction: column;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  background: var(--vp-c-bg-soft);
  transition: border-color 0.2s, transform 0.2s;
}

.gallery-card:hover {
  z-index: 1;
  border-color: var(--vp-c-brand-1);
  transform: translateY(-2px);
}

.gallery-cover {
  overflow: hidden;
  border-radius: 9px 9px 0 0;
  aspect-ratio: 2 / 1;
  background: var(--vp-c-default-soft);
}

.gallery-cover img {
  display: block;
  width: 100%;
  height: 100%;
  margin: 0;
  object-fit: cover;
}

.gallery-body {
  display: flex;
  flex: 1;
  flex-direction: column;
  padding: 16px 20px;
}

.gallery-body h2 {
  position: static;
  margin: 0;
  padding: 0;
  border: 0;
  font-size: 20px;
  line-height: 1.3;
}

.gallery-open {
  color: var(--vp-c-text-1);
  text-decoration: none;
}

.gallery-open::after {
  position: absolute;
  inset: 0;
  content: '';
}

.gallery-card:hover .gallery-open {
  color: var(--vp-c-brand-1);
}

.gallery-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 10px;
  align-items: center;
  margin-top: 8px;
}

.gallery-tags .gallery-input {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 10px;
  border-radius: 999px;
  background: var(--vp-c-default-soft);
  color: var(--vp-c-text-2);
  font-size: 12px;
  line-height: 20px;
}

.gallery-lock {
  width: 11px;
  height: 11px;
  flex: none;
}

.gallery-tags .gallery-note {
  color: var(--vp-c-text-3);
  font-size: 12px;
}

.gallery-metrics {
  position: relative;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(110px, 1fr));
  gap: 10px 16px;
  margin: 14px 0 0;
  padding: 10px 12px;
  border-radius: 8px;
  background: var(--vp-c-bg);
}

.gallery-metrics dt {
  color: var(--vp-c-text-3);
  font-size: 11px;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}

.gallery-help {
  position: relative;
  z-index: 2;
  display: inline-grid;
  width: 13px;
  height: 13px;
  margin-left: 3px;
  place-items: center;
  border: 1px solid var(--vp-c-text-3);
  border-radius: 50%;
  font-size: 9px;
  line-height: 1;
  letter-spacing: 0;
  vertical-align: 1px;
  cursor: help;
}

.gallery-help:hover,
.gallery-help:focus-visible {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
  outline: none;
}

.gallery-tip {
  position: absolute;
  right: 0;
  bottom: calc(100% + 6px);
  left: 0;
  z-index: 3;
  padding: 8px 10px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 6px;
  background: var(--vp-c-bg-elv);
  box-shadow: var(--vp-shadow-3);
  color: var(--vp-c-text-2);
  font-size: 12px;
  line-height: 1.5;
  letter-spacing: normal;
  text-transform: none;
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.15s;
}

.gallery-help:hover + .gallery-tip,
.gallery-help:focus + .gallery-tip {
  opacity: 1;
}

.gallery-metrics dd {
  margin: 2px 0 0;
  color: var(--vp-c-text-1);
  font-size: 14px;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
  font-weight: 600;
}

.gallery-hardware {
  display: flex;
  flex: 1;
  flex-direction: column;
  gap: 2px;
  margin: 12px 0 0;
  color: var(--vp-c-text-3);
  font-size: 12px;
  line-height: 1.5;
}

.gallery-footer {
  display: flex;
  gap: 12px;
  align-items: center;
  justify-content: space-between;
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid var(--vp-c-divider);
}

.gallery-contributors {
  display: flex;
  min-width: 0;
  flex-wrap: wrap;
  gap: 8px 16px;
}

.gallery-contributors a,
.gallery-source {
  position: relative;
  z-index: 1;
}

.gallery-contributors a {
  display: inline-flex;
  gap: 8px;
  align-items: center;
  color: var(--vp-c-text-2);
  font-size: 13px;
  text-decoration: none;
}

.gallery-contributors a:hover {
  color: var(--vp-c-brand-1);
}

.gallery-contributors img,
.gallery-initial {
  width: 24px;
  height: 24px;
  margin: 0;
  border-radius: 50%;
}

.gallery-initial {
  display: inline-grid;
  place-items: center;
  background: var(--vp-c-default-soft);
  color: var(--vp-c-text-1);
  font-size: 12px;
  font-weight: 600;
}

.gallery-source {
  flex: none;
  padding: 4px 10px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 6px;
  color: var(--vp-c-text-1);
  font-size: 13px;
  text-decoration: none;
}

.gallery-source:hover {
  border-color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-soft);
}
</style>
