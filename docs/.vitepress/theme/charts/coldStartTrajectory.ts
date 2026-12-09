import type { TrajectoryChart } from '../components/trajectoryChart'

// Cold-start runs with empty caches; each point is one call at its start time after the first call: [start s, latency s].
export const coldStartTrajectory: TrajectoryChart = {
  ariaLabel: 'Latency of successive calls of three encrypted workloads',
  context: 'Runs get faster over time',
  xLabel: 'Seconds since first call',
  plots: [
    {
      title: 'ResNet-20 · one CIFAR-10 image',
      call: 'Image inference',
      points: [[0, 2.584], [2.59, 0.715], [3.3, 0.652], [3.96, 0.954], [4.91, 0.58], [5.49, 0.796], [6.29, 0.622], [6.91, 0.599], [7.51, 0.605], [8.11, 0.591], [8.71, 0.534], [9.24, 0.537], [9.78, 0.534], [10.32, 0.535], [10.85, 0.535], [11.39, 0.535]],
    },
    {
      title: 'BERT-base · 128-token forward',
      call: '128-token forward',
      points: [[0, 18.251], [18.25, 12.675], [30.93, 13.319], [44.25, 12.29], [56.54, 12.344], [68.88, 12.391], [81.27, 12.429], [93.7, 12.454]],
    },
    {
      title: 'Llama 3.2 1B · 128-token prefill',
      call: '128-token prefill',
      points: [[0, 44.83], [44.83, 42.485], [87.32, 38.406], [125.72, 36.622], [162.35, 36.625], [198.97, 36.574], [235.54, 36.501], [272.05, 36.486]],
    },
  ],
}
