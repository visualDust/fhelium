<script setup lang="ts">
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'
import { data as apps } from '../../../gallery/gallery.data.mjs'

defineProps<{ part: 'back' | 'source' }>()
const { page } = useData()
const app = computed(() => apps.find((entry) => page.value.relativePath === `gallery/${entry.id}/index.md`))
</script>

<template>
  <template v-if="app">
    <template v-if="part === 'back'">
      <div class="gallery-top">
        <a class="gallery-back" :href="withBase('/gallery/')">← Back</a>
        <div class="gallery-top-end">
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
          <a class="gallery-source gallery-source-inline" :href="app.source" target="_blank" rel="noopener noreferrer">Source ↗</a>
        </div>
      </div>
      <details v-if="app.environment.length" class="gallery-environment">
        <summary>Environment<span>{{ app.hardware }}</span></summary>
        <div class="gallery-environment-groups">
          <section v-for="[group, entries] in app.environment" :key="group">
            <h3>{{ group }}</h3>
            <dl>
              <div v-for="[key, value] in entries" :key="key">
                <dt>{{ key }}</dt>
                <dd>{{ value }}</dd>
              </div>
            </dl>
          </section>
        </div>
      </details>
    </template>
    <a v-else class="gallery-source" :href="app.source" target="_blank" rel="noopener noreferrer">Source ↗</a>
  </template>
</template>

<style scoped>
.gallery-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}

.gallery-back {
  color: var(--vp-c-text-2);
  font-size: 14px;
  font-weight: 500;
  text-decoration: none;
}

.gallery-back:hover {
  color: var(--vp-c-brand-1);
}

.gallery-source {
  display: inline-block;
  align-self: flex-start;
  margin-bottom: 20px;
  padding: 7px 16px;
  border-radius: 999px;
  background: var(--vp-c-brand-1);
  color: var(--vp-c-white);
  font-size: 14px;
  font-weight: 600;
  text-decoration: none;
  transition: background-color 0.2s ease;
}

.gallery-source:hover {
  background: var(--vp-c-brand-2);
}

.gallery-source-inline {
  margin-bottom: 0;
}

.gallery-top-end {
  display: flex;
  gap: 20px;
  align-items: center;
}

.gallery-contributors {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 16px;
}

.gallery-contributors a {
  display: inline-flex;
  gap: 8px;
  align-items: center;
  color: var(--vp-c-text-2);
  font-size: 14px;
  font-weight: 500;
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

.gallery-environment {
  margin-bottom: 24px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  background: var(--vp-c-bg-soft);
}

.gallery-environment summary {
  display: flex;
  gap: 12px;
  align-items: baseline;
  padding: 10px 14px;
  color: var(--vp-c-text-1);
  font-size: 14px;
  font-weight: 600;
  list-style: none;
  cursor: pointer;
}

.gallery-environment summary::-webkit-details-marker {
  display: none;
}

.gallery-environment summary::after {
  flex: none;
  width: 7px;
  height: 7px;
  margin-left: auto;
  border-right: 1.5px solid var(--vp-c-text-2);
  border-bottom: 1.5px solid var(--vp-c-text-2);
  content: '';
  transform: translateY(-3px) rotate(45deg);
  transition: transform 0.2s;
}

.gallery-environment[open] summary::after {
  transform: translateY(1px) rotate(-135deg);
}

.gallery-environment summary span {
  min-width: 0;
  overflow: hidden;
  color: var(--vp-c-text-3);
  font-size: 13px;
  font-weight: 400;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.gallery-environment-groups {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
  gap: 16px 24px;
  padding: 4px 14px 14px;
}

.gallery-environment h3 {
  margin: 0 0 6px;
  padding: 0;
  border: 0;
  color: var(--vp-c-text-2);
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.04em;
  line-height: 1.5;
  text-transform: uppercase;
}

.gallery-environment dl {
  margin: 0;
}

.gallery-environment dl div {
  display: flex;
  gap: 12px;
  justify-content: space-between;
  padding: 3px 0;
  font-size: 13px;
  line-height: 1.5;
}

.gallery-environment dt {
  flex: none;
  color: var(--vp-c-text-3);
}

.gallery-environment dd {
  margin: 0;
  color: var(--vp-c-text-1);
  text-align: right;
}

@media (min-width: 80rem) {
  .gallery-source-inline {
    display: none;
  }
}
</style>
