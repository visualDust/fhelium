import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

import mathjax3 from 'markdown-it-mathjax3'
import { defineConfig, type HeadConfig } from 'vitepress'

const repository = 'https://github.com/VisualDust/fhelium'
const siteOrigin = process.env.DOCS_ORIGIN ?? 'https://fhelium.550w.host'
const base = process.env.DOCS_BASE ?? '/'
const siteDescription =
  'Tensor-native FHE execution across the stack.'
const socialTitle = 'FHElium — FHE, built from the tensor up.'
const socialDescription =
  'Tensor-native FHE execution across the stack, from Python tensor code to compiled CPU and GPU kernels.'

// Page URL as published in the sitemap and links: index pages end in `/`.
function pageUrl(relativePath: string): string {
  const path = relativePath.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '')
  return `${siteOrigin}${base}${path}`
}

// First prose paragraph of a Markdown page as plain text, for pages without a
// frontmatter description.
function leadParagraph(source: string): string | undefined {
  const body = source
    .replace(/^---\n[\s\S]*?\n---\n/, '')
    .replace(/^(```|~~~)[\s\S]*?^\1/gm, '')
    .replace(/^:::[\s\S]*?^:::/gm, '')
    .replace(/^\$\$[\s\S]*?^\$\$/gm, '')
  for (const block of body.split(/\n\s*\n/)) {
    const text = block.trim()
    if (!/^[A-Za-z*`[]/.test(text) || /^\* /.test(text)) {
      continue
    }
    // Code spans keep their characters; markup is removed from the prose.
    const plain = text
      .replace(/!\[[^\]]*\]\([^)]*\)/g, '')
      .replace(/\[((?:[^\]`]|`[^`]*`)+)\]\([^)]*\)/g, '$1')
      .split(/(`+[^`]+`+)/)
      .map((part) =>
        part.startsWith('`')
          ? part.replace(/^`+|`+$/g, '')
          : part
              .replace(/\$+([^$]+)\$+/g, '$1')
              .replace(/(\*\*|\*)(\S[^*]*?)\1/g, '$2')
              .replace(/<[^>]+>/g, ''),
      )
      .join('')
      .replace(/\s+/g, ' ')
      .trim()
    if (plain.length < 40 || plain.startsWith('Example source:')) {
      continue
    }
    if (plain.length <= 160) {
      return plain
    }
    return `${plain.slice(0, 157).replace(/\s+\S*$/, '')}…`
  }
  return undefined
}

const apiReferencePath = fileURLToPath(
  new URL('./api-reference.json', import.meta.url),
)
const apiSidebarPath = fileURLToPath(
  new URL('./api-sidebar.json', import.meta.url),
)
const apiReferences = JSON.parse(
  readFileSync(apiReferencePath, 'utf8'),
) as Record<string, string>
const apiSidebar = JSON.parse(readFileSync(apiSidebarPath, 'utf8'))

function installApiReferences(md: any) {
  md.core.ruler.after('normalize', 'fhelium-api-reference', (state: any) => {
    const lines = state.src.split('\n')
    const expanded: string[] = []

    for (let index = 0; index < lines.length; index += 1) {
      const match = /^:::\s+(fhelium(?:\.[A-Za-z_]\w*)*)\s*$/.exec(
        lines[index],
      )
      if (!match) {
        expanded.push(lines[index])
        continue
      }

      const reference = match[1]
      const generated = apiReferences[reference]
      if (generated === undefined) {
        throw new Error(`No generated API reference found for ${reference}`)
      }

      expanded.push('', generated, '')
      while (
        index + 1 < lines.length &&
        lines[index + 1].trim() !== '' &&
        /^[ \t]/.test(lines[index + 1])
      ) {
        index += 1
      }
    }

    state.src = expanded.join('\n')
  })
}

function installTables(md: any) {
  // Tables scroll inside a wrapper only when their narrowest layout exceeds
  // the content width. Code longer than 12 characters in cells may break
  // after `_`, `.`, `(`, `,`, `=` or `/`, so a column narrows at identifier
  // separators instead of inside a word.
  md.core.ruler.push('fhelium-table-code', (state: any) => {
    let depth = 0
    for (const token of state.tokens) {
      if (token.type === 'table_open') depth += 1
      else if (token.type === 'table_close') depth -= 1
      else if (depth > 0 && token.type === 'inline') {
        for (const child of token.children ?? []) {
          if (child.type !== 'code_inline') continue
          if (child.content.length <= 12) continue
          const text = md.utils.escapeHtml(child.content)
          child.type = 'html_inline'
          child.content = `<code>${text.replace(/([_(,=/]|\.(?!\.))/gu, '$1<wbr>')}</code>`
        }
      }
    }
  })
  const renderOpen = md.renderer.rules.table_open ?? ((tokens: any[], index: number, options: any, env: any, self: any) => self.renderToken(tokens, index, options))
  const renderClose = md.renderer.rules.table_close ?? ((tokens: any[], index: number, options: any, env: any, self: any) => self.renderToken(tokens, index, options))
  md.renderer.rules.table_open = (tokens: any[], index: number, options: any, env: any, self: any) =>
    `<div class="table-wrap">${renderOpen(tokens, index, options, env, self)}`
  md.renderer.rules.table_close = (tokens: any[], index: number, options: any, env: any, self: any) =>
    `${renderClose(tokens, index, options, env, self)}</div>`
}

function installMermaid(md: any) {
  const renderFence = md.renderer.rules.fence.bind(md.renderer.rules)

  md.renderer.rules.fence = (
    tokens: any[],
    index: number,
    options: any,
    env: any,
    self: any,
  ) => {
    const token = tokens[index]
    if (token.info.trim().split(/\s+/u)[0] === 'mermaid') {
      return `<MermaidDiagram code="${encodeURIComponent(token.content)}" />`
    }
    return renderFence(tokens, index, options, env, self)
  }
}

const learningSidebar = [
  {
    text: 'Start here',
    items: [
      { text: 'Overview', link: '/tutorial/' },
      { text: 'Installation', link: '/tutorial/installation' },
    ],
  },
  {
    text: 'Eager',
    collapsed: false,
    items: [
      { text: '01 - Basic CKKS workflow', link: '/tutorial/basic-ckks-workflow' },
      { text: '02 - Evaluation keys', link: '/tutorial/key-materials' },
      { text: '03 - Modulus chain and scale', link: '/tutorial/level-and-scale' },
      { text: '04 - NTT reuse and late relinearization', link: '/tutorial/late-relinearization-and-ntt-reuse' },
      { text: '05 - Rotation hoisting', link: '/tutorial/rotation-hoisting' },
      { text: '06 - Homogeneous batching', link: '/tutorial/homogeneous-batching' },
      { text: '07 - Compressed plaintexts', link: '/tutorial/compressed-plaintext' },
    ],
  },
  {
    text: 'Algorithms',
    collapsed: false,
    items: [
      { text: '08 - Linear layer and polynomial activation', link: '/tutorial/linear-layer-and-polynomial' },
      { text: '09 - Bootstrapping', link: '/tutorial/composable-ckks-bootstrap' },
    ],
  },
  {
    text: 'Values and storage',
    collapsed: false,
    items: [
      { text: '10 - Value movement and files', link: '/tutorial/value-memory-and-persistence' },
      { text: '11 - Named values and generations', link: '/tutorial/value-store' },
    ],
  },
  {
    text: 'Compile',
    collapsed: false,
    items: [
      { text: '12 - Compile a layer', link: '/tutorial/compile-layer' },
      { text: '13 - Captured IR and pass pipelines', link: '/tutorial/compose-and-execute-compile-pipeline' },
      { text: '14 - A Python rewrite pass', link: '/tutorial/customize-compile-pass-and-pipeline' },
      { text: '15 - Export and load a compiled callable', link: '/tutorial/export-and-load' },
    ],
  },
  {
    text: 'Runtime',
    collapsed: false,
    items: [
      { text: '16 - Double-buffered serving', link: '/tutorial/reusable-value-buffer' },
      { text: '17 - Compiled CUDA Graphs', link: '/tutorial/compiled-cuda-graphs' },
    ],
  },
  {
    text: 'Residency',
    collapsed: false,
    items: [
      { text: '18 - Manual Residency', link: '/tutorial/manual-residency' },
      { text: '19 - Automatic Residency admission', link: '/tutorial/automatic-residency' },
    ],
  },
  {
    text: 'Distributed',
    collapsed: false,
    items: [
      { text: '20 - Data-parallel encrypted batches', link: '/tutorial/spmd-independent-ciphertexts' },
      { text: '21 - Additive partial results', link: '/tutorial/spmd-rotation-parallel-matvec' },
      { text: '22 - RNS-sharded execution', link: '/tutorial/spmd-limb-parallel-pipeline' },
      { text: '23 - Compiled ciphertext all-reduce', link: '/tutorial/rank-local-collective-ir' },
    ],
  },
]

const howToSidebar = [
  {
    text: 'How-to guides',
    items: [
      { text: 'Overview', link: '/how-to/' },
    ],
  },
  {
    text: 'Describe and execute calculations',
    items: [
      { text: 'Write computations with operators', link: '/how-to/use-ciphertext-operators' },
      { text: 'Compile a callable', link: '/how-to/compile-callable' },
      { text: 'Choose compile boundaries', link: '/how-to/choose-compile-boundaries' },
      { text: 'Compose a pass pipeline', link: '/how-to/compose-pass-pipeline' },
      { text: 'Inspect compiled IR', link: '/how-to/inspect-compiled-ir' },
    ],
  },
  {
    text: 'Parameters and implementations',
    items: [
      { text: 'Choose parameters and modulus chain', link: '/how-to/choose-preset-and-level' },
      { text: 'Manage evaluation keys', link: '/how-to/provision-keyset' },
      { text: 'Choose operation implementations', link: '/how-to/select-operation-implementation' },
      { text: 'Choose an NTT implementation', link: '/how-to/choose-ntt-implementation' },
    ],
  },
  {
    text: 'Bootstrapping',
    items: [
      { text: 'Compose a bootstrap plan', link: '/how-to/compose-bootstrap-circuit' },
      { text: 'Implement a bootstrap component', link: '/how-to/implement-bootstrap-component' },
    ],
  },
  {
    text: 'Materials and deployment',
    items: [
      { text: 'Deploy a compiled callable', link: '/how-to/deploy-compiled-callable' },
      { text: 'Serve compiled requests', link: '/how-to/serve-compiled-requests' },
      { text: 'Store named values', link: '/how-to/manage-value-store' },
      { text: 'Place computation on CPU or CUDA', link: '/how-to/switch-cpu-cuda' },
      { text: 'Call the native library from C++', link: '/how-to/call-native-library-from-cpp' },
    ],
  },
  {
    text: 'Repeated execution and memory',
    items: [
      { text: 'Use CUDA Graphs', link: '/how-to/use-cuda-graphs' },
      { text: 'Manage CUDA memory', link: '/how-to/manage-cuda-memory' },
      { text: 'Diagnose a Residency failure', link: '/how-to/diagnose-residency-failure' },
    ],
  },
  {
    text: 'Distributed execution',
    items: [
      { text: 'Partition work across GPUs', link: '/how-to/choose-multi-gpu-partition' },
      { text: 'Diagnose a distributed hang', link: '/how-to/diagnose-distributed-hang' },
    ],
  },
  {
    text: 'Diagnosis and performance',
    items: [
      { text: 'Diagnose value-state errors', link: '/how-to/diagnose-value-state-mismatch' },
      { text: 'Diagnose Compile failures', link: '/how-to/diagnose-compile-failures' },
      { text: 'Inspect runtime and topology', link: '/how-to/inspect-runtime-and-cuda' },
      { text: 'Measure and optimize a workload', link: '/how-to/measure-and-optimize' },
      { text: 'Choose a batch size', link: '/how-to/choose-homogeneous-batch-size' },
      { text: 'Run and submit a benchmark', link: '/benchmarks/run-and-submit' },
    ],
  },
  {
    text: 'Experimental',
    items: [
      { text: 'Translate HEIR programs', link: '/how-to/translate-heir-programs' },
      { text: 'Use multiparty CKKS', link: '/how-to/use-multiparty-ckks' },
    ],
  },
]

const developerSidebar = [
  {
    text: 'Developer Guide',
    items: [
      { text: 'Overview', link: '/developer/' },
    ],
  },
  {
    text: 'Architecture overview',
    items: [
      { text: 'Execution stack', link: '/developer/engine-native-stack' },
      { text: 'Source tree', link: '/developer/source-tree' },
      { text: 'Security', link: '/developer/security' },
    ],
  },
  {
    text: 'Values and operations',
    items: [
      { text: 'Value state and Eager execution', link: '/developer/compiler-state-and-eager-execution' },
      { text: 'Operation definitions and registration', link: '/developer/operation-registration-and-selection' },
      { text: 'Operations and implementations', link: '/developer/ir-operation-implementation-index' },
    ],
  },
  {
    text: 'Compiler',
    items: [
      { text: 'Dialects, capture, and passes', link: '/developer/ir-capture-and-passes' },
      { text: 'Materials and preparation functions', link: '/developer/materials-and-preparation' },
      { text: 'Platform models and transfer costs', link: '/developer/platform-and-cost' },
    ],
  },
  {
    text: 'Built-in passes',
    collapsed: true,
    items: [
      { text: 'Pass index', link: '/developer/passes/' },
      { text: 'fhelium-assign-ckks-bases', link: '/developer/passes/assign-ckks-bases' },
      { text: 'fhelium-assign-ckks-scales', link: '/developer/passes/assign-ckks-scales' },
      { text: 'fhelium-factor-rotations', link: '/developer/passes/factor-rotations' },
      { text: 'fhelium-place-ckks-management', link: '/developer/passes/place-ckks-management' },
      { text: 'fhelium-lower-logical-to-ckks', link: '/developer/passes/lower-logical-to-ckks' },
      { text: 'fhelium-sink-mod-switch', link: '/developer/passes/sink-mod-switch' },
      { text: 'fhelium-select-key-layouts', link: '/developer/passes/select-key-layouts' },
      { text: 'fhelium-outline-preparation', link: '/developer/passes/outline-preparation' },
      { text: 'fhelium-recover-structured-sums', link: '/developer/passes/recover-structured-sums' },
      { text: 'fhelium-group-plaintext-operands', link: '/developer/passes/group-plaintext-operands' },
      { text: 'fhelium-hoist-rotations', link: '/developer/passes/hoist-rotations' },
      { text: 'fhelium-lower-ckks-to-rns', link: '/developer/passes/lower-ckks-to-rns' },
      { text: 'fhelium-fuse-rns', link: '/developer/passes/fuse-rns' },
    ],
  },
  {
    text: 'Backend execution',
    items: [
      { text: 'Lowering, linking, and the Runner', link: '/developer/linking-and-runner' },
      { text: 'Generated kernels and fusion', link: '/developer/compiled-execution-and-kernels' },
    ],
  },
  {
    text: 'Arithmetic implementations',
    items: [
      { text: 'Encoding, randomness, and keys', link: '/developer/encoding-randomness-and-keys' },
      { text: 'RNS and NTT', link: '/developer/rns-and-ntt' },
      { text: 'Multiplication, key switching, and rescale', link: '/developer/multiplication-keyswitch-rescale' },
      { text: 'Compressed plaintext', link: '/developer/compressed-plaintext-internals' },
      { text: 'CKKS bootstrap internals', link: '/developer/composable-ckks-bootstrap' },
    ],
  },
  {
    text: 'Runtime, storage, and communication',
    items: [
      { text: 'The compile cache', link: '/developer/compilation-persistence' },
      { text: 'Compiled artifact format', link: '/developer/compiled-artifact-format' },
      { text: 'ValueStore format', link: '/developer/value-store-v1' },
      { text: 'Buffers and CUDA Graphs', link: '/developer/execution-buffers-and-cuda-graphs' },
      { text: 'Residency state and ownership', link: '/developer/residency-state-and-ownership' },
      { text: 'Residency plans and execution', link: '/developer/residency-plans-and-execution' },
      { text: 'Distributed execution', link: '/developer/distributed-internals' },
    ],
  },
  {
    text: 'Contributing',
    items: [
      { text: 'Contributor guide', link: '/developer/contributing' },
      { text: 'Native operator workflow', link: '/developer/native-operator-workflow' },
      { text: 'Binary packaging', link: '/developer/binary-packaging-and-release' },
      { text: 'Documentation tooling', link: '/developer/documentation' },
    ],
  },
]

const aboutSidebar = [
  {
    text: 'About FHElium',
    link: '/about/',
  },
  {
    text: 'Research',
    link: '/about/research',
  },
  {
    text: 'Branding',
    link: '/about/branding',
  },
]

export default defineConfig({
  lang: 'en-US',
  title: 'FHElium',
  description: siteDescription,
  base,
  cleanUrls: true,
  lastUpdated: true,
  vite: {
    server: {
      watch: {
        // Production output and Vite's dependency cache are generated trees;
        // watching them wastes inotify entries and can exhaust shared hosts.
        ignored: ['**/.vitepress/dist/**', '**/.vitepress/cache/**'],
      },
    },
    build: {
      // Mermaid diagram renderers are lazy-loaded as independent chunks.
      chunkSizeWarningLimit: 750,
    },
  },
  vue: {
    template: {
      compilerOptions: {
        // MathJax emits custom wrapper elements around its accessible SVG.
        isCustomElement: (tag) => tag.startsWith('mjx-'),
      },
    },
  },
  sitemap: {
    hostname: `${siteOrigin}${base}`,
    // Search engines are given the guides; generated API reference pages stay reachable through links.
    transformItems: (items) => items.filter((item) => !item.url.startsWith('api/')),
  },
  markdown: {
    lineNumbers: true,
    config(md) {
      installApiReferences(md)
      installMermaid(md)
      installTables(md)
      md.use(mathjax3)
    },
  },
  head: [
    [
      'link',
      {
        rel: 'icon',
        type: 'image/svg+xml',
        href: `${base}brand/fhelium-mark.svg`,
      },
    ],
    [
      'meta',
      {
        name: 'theme-color',
        content: '#f7f7f2',
        media: '(prefers-color-scheme: light)',
      },
    ],
    [
      'meta',
      {
        name: 'theme-color',
        content: '#11131a',
        media: '(prefers-color-scheme: dark)',
      },
    ],
    ['meta', { name: 'color-scheme', content: 'light dark' }],
    ['meta', { property: 'og:type', content: 'website' }],
    ['meta', { property: 'og:site_name', content: 'FHElium' }],
    [
      'meta',
      {
        property: 'og:image',
        content: `${siteOrigin}${base}brand/fhelium-social-card.png`,
      },
    ],
    ['meta', { property: 'og:image:width', content: '1200' }],
    ['meta', { property: 'og:image:height', content: '630' }],
    [
      'meta',
      {
        property: 'og:image:alt',
        content:
          'FHElium — FHE, built from the tensor up. Tensor-native FHE execution across the stack.',
      },
    ],
    ['meta', { name: 'twitter:card', content: 'summary_large_image' }],
    [
      'meta',
      {
        name: 'twitter:image',
        content: `${siteOrigin}${base}brand/fhelium-social-card.png`,
      },
    ],
  ],
  transformPageData(pageData, { siteConfig }) {
    if (pageData.frontmatter.description || pageData.frontmatter.layout === 'home') {
      return
    }
    const source = readFileSync(join(siteConfig.srcDir, pageData.filePath), 'utf8')
    const description = leadParagraph(source)
    if (description) {
      pageData.description = description
    }
  },
  transformHead({ pageData }) {
    if (pageData.isNotFound) {
      return
    }
    const url = pageUrl(pageData.relativePath)
    const home = pageData.frontmatter.layout === 'home'
    const title = home || !pageData.title ? socialTitle : `${pageData.title} | FHElium`
    const description = home ? socialDescription : pageData.description || siteDescription
    const head: HeadConfig[] = [
      ['link', { rel: 'canonical', href: url }],
      ['meta', { property: 'og:url', content: url }],
      ['meta', { property: 'og:title', content: title }],
      ['meta', { property: 'og:description', content: description }],
      ['meta', { name: 'twitter:title', content: title }],
      ['meta', { name: 'twitter:description', content: description }],
    ]
    return head
  },
  themeConfig: {
    logo: '/brand/fhelium-mark.svg',
    nav: [
      { text: 'Learn', link: '/tutorial/' },
      { text: 'Concepts', link: '/concepts/' },
      { text: 'How-to', link: '/how-to/' },
      { text: 'Gallery', link: '/gallery/' },
      { text: 'Benchmarks', link: '/benchmarks/' },
      { text: 'Developer', link: '/developer/' },
      { text: 'Blog', link: '/blog/' },
      { text: 'API', link: '/api/' },
      { text: 'About', link: '/about/' },
    ],
    sidebar: {
      '/benchmarks/': [{
        text: 'Benchmarks',
        items: [
          { text: 'Results', link: '/benchmarks/' },
          { text: 'Methodology', link: '/benchmarks/methodology' },
          { text: 'Run and submit', link: '/benchmarks/run-and-submit' },
        ],
      }],
      '/tutorial/': learningSidebar,
      '/concepts/': [
        {
          text: 'Foundations',
          items: [
            { text: 'Overview', link: '/concepts/' },
            {
              text: 'Terminology and mathematical model',
              link: '/concepts/terminology-and-mathematical-model',
            },
          ],
        },
        {
          text: 'Architecture',
          items: [
            {
              text: 'Architecture',
              link: '/concepts/architecture/system-overview',
            },
            {
              text: 'Ownership and responsibilities',
              link: '/concepts/architecture/ownership-and-responsibilities',
            },
          ],
        },
        {
          text: 'Compilation',
          items: [
            {
              text: 'Compiler IR',
              link: '/concepts/compiler-ir',
            },
            {
              text: 'Compile pipeline',
              link: '/concepts/compile-pipeline',
            },
          ],
        },
        {
          text: 'CKKS semantics',
          items: [
            {
              text: 'Configuration and modulus chain',
              link: '/concepts/ckks/context-and-modulus-chain',
            },
            {
              text: 'Value model and identity',
              link: '/concepts/ckks/value-model-and-identity',
            },
            {
              text: 'Value-state transitions',
              link: '/concepts/ckks/value-state-transitions',
            },
            {
              text: 'Evaluator operation transitions',
              link: '/concepts/ckks/evaluator-operation-transitions',
            },
            {
              text: 'Ciphertext operators',
              link: '/concepts/ckks/ciphertext-operators',
            },
            {
              text: 'Key lifecycle',
              link: '/concepts/ckks/key-lifecycle',
            },
          ],
        },
        {
          text: 'Distributed execution',
          items: [
            {
              text: 'Rank-local SPMD model',
              link: '/concepts/distributed/spmd-model',
            },
            {
              text: 'Communication semantics',
              link: '/concepts/distributed/communication-semantics',
            },
          ],
        },
        {
          text: 'Execution and lifecycle',
          items: [
            {
              text: 'Compiled execution',
              link: '/concepts/execution/compiled-execution',
            },
            {
              text: 'Value signatures and buffers',
              link: '/concepts/execution/signatures-and-buffers',
            },
            {
              text: 'Persistence and artifacts',
              link: '/concepts/execution/serialization-and-artifacts',
            },
            {
              text: 'Residency lifetimes',
              link: '/concepts/execution/residency-lifetimes',
            },
          ],
        },
        {
          text: 'Advanced CKKS mechanisms',
          items: [
            {
              text: 'Composable CKKS bootstrapping',
              link: '/concepts/ckks/composable-bootstrapping',
            },
          ],
        },
        {
          text: 'Performance',
          items: [
            {
              text: 'CKKS workload cost model',
              link: '/concepts/performance/cost-model',
            },
            {
              text: 'Program graphs and executions',
              link: '/concepts/performance/graphs-and-executions',
            },
          ],
        },
      ],
      '/how-to/': howToSidebar,
      '/developer/': developerSidebar,
      ...apiSidebar,
      '/about/': aboutSidebar,
    },
    search: {
      provider: 'local',
    },
    outline: {
      level: [2, 3],
      label: 'On this page',
    },
    editLink: {
      pattern: `${repository}/edit/main/docs/:path`,
      text: 'Edit this page on GitHub',
    },
    socialLinks: [{ icon: 'github', link: repository }],
    externalLinkIcon: true,
    docFooter: {
      prev: 'Previous page',
      next: 'Next page',
    },
    lastUpdated: {
      text: 'Last updated',
      formatOptions: {
        dateStyle: 'medium',
        timeStyle: 'short',
      },
    },
    returnToTopLabel: 'Back to top',
    sidebarMenuLabel: 'Menu',
    darkModeSwitchLabel: 'Appearance',
    footer: {
      message: 'Towards full-stack encrypted execution infrastructures',
      copyright: 'Released under the MIT License or the Apache License 2.0. Copyright <a href="https://github.com/VisualDust" target="_blank" rel="noopener noreferrer">VisualDust</a> and <a href="https://github.com/VisualDust/fhelium/graphs/contributors" target="_blank" rel="noopener noreferrer">FHElium contributors</a>',
    },
  },
})
