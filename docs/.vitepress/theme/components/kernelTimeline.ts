/** One kernel or copy: family index, start offset and duration in microseconds. */
export type KernelRow = [family: number, startUs: number, durationUs: number]

export interface KernelTimelineRow {
  label: string
  /** Median call time. */
  medianMs: number
  windowMs: number
  kernels: KernelRow[]
}

export interface KernelTimelineChart {
  ariaLabel: string
  context: string
  /** Start of the displayed window; earlier kernels are not drawn. */
  startMs?: number
  families: { label: string, light: string, dark: string }[]
  rows: KernelTimelineRow[]
}
