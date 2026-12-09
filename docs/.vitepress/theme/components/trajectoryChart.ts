/** One call: start time after the first call and latency, both in seconds. */
export type TrajectoryPoint = [startS: number, latencyS: number]

export interface TrajectoryPlot {
  title: string
  call: string
  points: TrajectoryPoint[]
}

export interface TrajectoryChart {
  ariaLabel: string
  context: string
  xLabel: string
  plots: TrajectoryPlot[]
}
