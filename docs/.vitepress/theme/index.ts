import { inject as injectAnalytics } from '@vercel/analytics'
import { injectSpeedInsights } from '@vercel/speed-insights'
import DefaultTheme from 'vitepress/theme'
import { inBrowser, type Router, type Theme } from 'vitepress'
import { defineAsyncComponent, h } from 'vue'

import BlogIndex from './components/BlogIndex.vue'
import DocCard from './components/DocCard.vue'
import DocGrid from './components/DocGrid.vue'
import GalleryAppActions from './components/GalleryAppActions.vue'
import HomeControlExplorer from './components/HomeControlExplorer.vue'
import HomeCompileTimeline from './components/HomeCompileTimeline.vue'
import HomeHero from './components/HomeHero.vue'
import HomeUsageTabs from './components/HomeUsageTabs.vue'
import InstallCommand from './components/InstallCommand.vue'
import MermaidDiagram from './components/MermaidDiagram.vue'
import NttBackendSelectionChart from './components/NttBackendSelectionChart.vue'
import './custom.css'

function installVercelObservability(router: Router): void {
  if (!inBrowser) return

  injectAnalytics({ framework: 'vitepress' })
  const speedInsights = injectSpeedInsights({
    framework: 'vitepress',
    route: router.route.path,
  })
  if (speedInsights === null) return

  const previousAfterRouteChange = router.onAfterRouteChange
  router.onAfterRouteChange = async (to) => {
    await previousAfterRouteChange?.(to)
    speedInsights.setRoute(to)
  }
}

export default {
  extends: DefaultTheme,
  Layout: () =>
    h(DefaultTheme.Layout, null, {
      'doc-before': () => h(GalleryAppActions, { part: 'back' }),
      'aside-outline-before': () => h(GalleryAppActions, { part: 'source' }),
    }),
  enhanceApp({ app, router }) {
    installVercelObservability(router)
    app.component('BlogIndex', BlogIndex)
    app.component('DocCard', DocCard)
    app.component('DocGrid', DocGrid)
    app.component('HomeControlExplorer', HomeControlExplorer)
    app.component('HomeCompileTimeline', HomeCompileTimeline)
    app.component('HomeHero', HomeHero)
    app.component('HomeUsageTabs', HomeUsageTabs)
    app.component('InstallCommand', InstallCommand)
    app.component('MermaidDiagram', MermaidDiagram)
    app.component('NttBackendSelectionChart', NttBackendSelectionChart)
  },
} satisfies Theme
