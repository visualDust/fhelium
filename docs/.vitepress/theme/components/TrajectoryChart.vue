<script setup lang="ts">
import type { TrajectoryChart, TrajectoryPlot } from './trajectoryChart'

defineProps<{ chart: TrajectoryChart }>()

const WIDTH = 320
const HEIGHT = 150
const LEFT = 34
const RIGHT = 8
const TOP = 8
const BOTTOM = 20

// Round ticks giving about three intervals within [low, high].
function ticks(low: number, high: number, intervals = 3): number[] {
  const raw = (high - low) / intervals
  const magnitude = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map(f => f * magnitude).find(s => s >= raw)!
  const values: number[] = []
  for (let v = Math.ceil(low / step) * step; v <= high; v += step) values.push(Number(v.toPrecision(3)))
  return values
}

// Each panel spans its own latency range, so the three curves use the same height.
function frame(plot: TrajectoryPlot) {
  const latencies = plot.points.map(p => p[1])
  const fastest = Math.min(...latencies)
  const slowest = Math.max(...latencies)
  const pad = (slowest - fastest) * 0.12
  const yLow = fastest - pad
  const yHigh = slowest + pad
  const xMax = Math.max(...plot.points.map(p => p[0])) * 1.04
  const x = (v: number) => LEFT + (v / xMax) * (WIDTH - LEFT - RIGHT)
  const y = (v: number) => TOP + ((yHigh - v) / (yHigh - yLow)) * (HEIGHT - TOP - BOTTOM)
  return {
    x,
    y,
    top: y(slowest),
    bottom: y(fastest),
    // Share of the slow color: 100% at the slowest call, 0% at the fastest.
    slow: (v: number) => Math.round(((v - fastest) / (slowest - fastest)) * 100),
    xTicks: ticks(0, xMax),
    yTicks: ticks(yLow, yHigh),
    path: plot.points.map(([s, l], i) => `${i ? 'L' : 'M'}${x(s)} ${y(l)}`).join(' '),
  }
}
</script>

<template>
  <section class="trajectory" :aria-label="chart.ariaLabel">
    <p class="trajectory-context">{{ chart.context }}</p>
    <div class="trajectory-panels">
      <figure v-for="(plot, index) in chart.plots" :key="plot.title" class="trajectory-panel">
        <figcaption>{{ plot.title }}</figcaption>
        <svg v-for="f in [frame(plot)]" :key="plot.title" :viewBox="`0 0 ${WIDTH} ${HEIGHT}`" role="img" :aria-label="plot.title">
          <line v-for="v in f.yTicks" :key="`g${v}`" class="grid" :x1="LEFT" :x2="WIDTH - RIGHT" :y1="f.y(v)" :y2="f.y(v)" />
          <text v-for="v in f.yTicks" :key="`y${v}`" class="tick" :x="LEFT - 6" :y="f.y(v) + 3" text-anchor="end">{{ v }} s</text>
          <text v-for="v in f.xTicks" :key="`x${v}`" class="tick" :x="f.x(v)" :y="HEIGHT - 4" text-anchor="middle">{{ v }}</text>
          <linearGradient :id="`trajectory-${index}`" gradientUnits="userSpaceOnUse" x1="0" x2="0" :y1="f.top" :y2="f.bottom">
            <stop offset="0" class="stop-slow" />
            <stop offset="1" class="stop-fast" />
          </linearGradient>
          <path class="line" :d="f.path" :stroke="`url(#trajectory-${index})`" />
          <circle v-for="([s, l], i) in plot.points" :key="i" class="point" :cx="f.x(s)" :cy="f.y(l)" r="2.75" :style="{ fill: `color-mix(in oklab, var(--trajectory-slow) ${f.slow(l)}%, var(--trajectory-fast))` }">
            <title>{{ plot.call }} {{ i + 1 }}: {{ l.toFixed(2) }} s</title>
          </circle>
        </svg>
      </figure>
    </div>
    <p class="trajectory-axis">{{ chart.xLabel }}</p>
  </section>
</template>

<style scoped>
.trajectory {
  --trajectory-slow: #c07a2c;
  --trajectory-fast: #087e6d;
}
:global(.dark) .trajectory { --trajectory-slow: #e0a463; --trajectory-fast: #69d6bb; }

.trajectory-context { margin: 0 0 10px; padding: 0 4px; color: var(--vp-c-text-3); font-size: 10px; }

.trajectory-panels { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); }
.trajectory-panel { margin: 0; padding: 0 14px; }
.trajectory-panel + .trajectory-panel { border-left: 1px solid color-mix(in srgb, var(--fhe-c-border) 60%, transparent); }
.trajectory-panel:first-child { padding-left: 4px; }
.trajectory-panel:last-child { padding-right: 4px; }
figcaption { margin-bottom: 6px; color: var(--vp-c-text-2); font-size: 12px; font-weight: 600; }

svg { display: block; width: 100%; height: auto; overflow: visible; }
.grid { stroke: var(--fhe-c-border); stroke-width: 1; opacity: .5; }
.tick { fill: var(--vp-c-text-3); font-size: 9px; }
.line { fill: none; stroke-width: 1.75; stroke-linejoin: round; }
.stop-slow { stop-color: var(--trajectory-slow); }
.stop-fast { stop-color: var(--trajectory-fast); }

.trajectory-axis { margin: 6px 0 0; color: var(--vp-c-text-3); font-size: 10px; text-align: center; }

@media (max-width: 720px) {
  .trajectory-panels { grid-template-columns: 1fr; gap: 14px; }
  .trajectory-panel, .trajectory-panel:first-child, .trajectory-panel:last-child { padding: 0 4px; }
  .trajectory-panel + .trajectory-panel { border-left: 0; }
}
</style>
