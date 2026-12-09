---
title: Gallery
description: Applications built with FHElium.
layout: page
---

<script setup lang="ts">
import GalleryGrid from '../.vitepress/theme/components/GalleryGrid.vue'
</script>

<div class="gallery-page vp-doc">

<div class="gallery-head">

# Gallery

<div class="gallery-actions"><a href="./submit">Submit an app</a></div>

</div>

<GalleryGrid />

</div>

<style scoped>
.gallery-page {
  max-width: 1440px;
  margin: 0 auto;
  padding: 48px 32px 96px;
}

.gallery-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}

.gallery-head h1 {
  margin: 0;
}

.gallery-actions {
  display: flex;
  gap: 12px;
  align-items: center;
}

.gallery-actions a {
  padding: 7px 12px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 7px;
  color: var(--vp-c-text-1);
  font-size: 14px;
  text-decoration: none;
}

.gallery-actions a:hover {
  border-color: var(--vp-c-brand-1);
  background: var(--vp-c-brand-soft);
}
</style>
