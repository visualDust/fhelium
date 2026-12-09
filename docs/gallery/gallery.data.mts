import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineLoader } from 'vitepress'

const root = dirname(fileURLToPath(import.meta.url))

export interface Contributor {
  name: string
  url: string
  avatar: string | null
}

export interface Metric {
  key: string
  value: string
  description: string | null
}

export interface GalleryApp {
  id: string
  title: string
  input: string
  note: string | null
  cover: string | null
  source: string
  fhelium: string
  hardware: string
  environment: [string, [string, string][]][]
  contributors: Contributor[]
  performance: Metric[]
}

declare const data: GalleryApp[]
export { data }

const coverTypes: Record<string, string> = { svg: 'image/svg+xml', png: 'image/png', webp: 'image/webp' }

function cover(directory: string): string | null {
  for (const [extension, type] of Object.entries(coverTypes)) {
    const path = join(directory, `cover.${extension}`)
    if (existsSync(path)) return `data:${type};base64,${readFileSync(path).toString('base64')}`
  }
  return null
}

export default defineLoader({
  watch: ['./*/gallery.json', './*/cover.*'],
  load(): GalleryApp[] {
    const ids = readdirSync(root, { withFileTypes: true })
      .filter((entry) => entry.isDirectory() && existsSync(join(root, entry.name, 'gallery.json')))
      .map((entry) => entry.name)
    return ids.map((id) => {
      const directory = join(root, id)
      const record = JSON.parse(readFileSync(join(directory, 'gallery.json'), 'utf8'))
      const commit: string | undefined = record.fhelium.commit
      const fhelium = commit ? `${record.fhelium.version} (${commit.slice(0, 7)})` : record.fhelium.version
      const software = { FHElium: fhelium, ...record.environment?.Software }
      return {
        id,
        title: record.title,
        input: record.input,
        note: record.note ?? null,
        cover: cover(directory),
        source: record.source,
        fhelium,
        hardware: record.hardware,
        environment: Object.entries({ ...record.environment, Software: software }).map(([group, entries]) => [
          group,
          Object.entries(entries as Record<string, string>),
        ]),
        contributors: record.contributors.map((person: { name: string; url: string; avatar?: string }) => ({
          ...person,
          avatar: person.avatar ?? null,
        })),
        performance: record.performance.map((metric: Metric) => ({ ...metric, description: metric.description ?? null })),
      }
    })
  },
})
