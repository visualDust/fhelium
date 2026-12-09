<script setup lang="ts">
import { coldStartTrajectory } from '../charts/coldStartTrajectory'
import { compileTimeline } from '../charts/compileTimeline'
import KernelTimeline from './KernelTimeline.vue'
import TrajectoryChart from './TrajectoryChart.vue'
</script>

<template>
  <div class="jit-card">
    <KernelTimeline :chart="compileTimeline" />
    <hr />
    <TrajectoryChart :chart="coldStartTrajectory" />
  </div>
</template>

<style scoped>
.jit-card {
  margin: 20px 0 30px;
  padding: 14px;
  border: 1px solid color-mix(in srgb, var(--fhe-c-border) 72%, var(--fhe-c-divider));
  border-radius: 12px;
  background:
    radial-gradient(circle at 84% 0%, color-mix(in srgb, var(--fhe-c-brand) 6%, transparent), transparent 36%),
    var(--fhe-c-surface);
  box-shadow: 0 2px 4px color-mix(in srgb, var(--fhe-c-text-1) 4%, transparent), 0 22px 54px color-mix(in srgb, var(--fhe-c-text-1) 9%, transparent);
}
hr {
  margin: 16px 0 14px;
  border: 0;
  border-top: 1px solid color-mix(in srgb, var(--fhe-c-border) 60%, transparent);
}
</style>
