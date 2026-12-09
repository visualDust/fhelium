---
title: Submit an app
description: Format and submit an app for the FHElium gallery.
---

# Submit an app

Each gallery app is a directory under `docs/gallery/` in the FHElium repository. Add one through a pull request.

## Format

```text
docs/gallery/<app>/
├── index.md         # the app's page
├── gallery.json     # the gallery card
└── cover.svg        # optional; or cover.png / cover.webp, shown at 2:1
```

The directory name becomes the page address, such as `/gallery/<app>/`.

### `gallery.json`

```json
{
  "title": "ResNet-20 (vanilla)",
  "source": "https://github.com/USERNAME/REPO/tree/main/resnet20",
  "input": "3×32×32 image",
  "note": "ReLU ranges calibrated",
  "contributors": [{ "name": "Jane Doe", "url": "https://github.com/USERNAME", "avatar": "https://github.com/USERNAME.png?size=64" }],
  "fhelium": { "version": "0.60.1" },
  "hardware": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 300 W",
  "environment": {
    "CPU": { "Model": "AMD Ryzen Threadripper PRO 9965WX", "Cores": "24 cores, 48 threads" },
    "Interconnect": { "Host link": "PCIe 5.0 x16", "Host-to-device bandwidth": "57.0 GB/s pinned" }
  },
  "performance": [
    { "key": "Compiled", "value": "541.4 ms", "description": "Median latency of one request with the compiled program" },
    { "key": "GPU memory", "value": "10.60 GB", "description": "Peak reserved GPU memory of the compiled run" }
  ]
}
```

| Field | Content |
| --- | --- |
| `title` | Display name |
| `source` | Link to the app's code |
| `input` | Size of one request, such as `3×32×32 image` or `128 tokens` |
| `note` | Optional short text shown on the card, such as how the weights or approximation ranges were prepared |
| `contributors` | `name` and `url` of each contributor, and an optional `avatar` image URL |
| `fhelium` | FHElium `version`, and optionally the `commit` of a source build; shown on the card and under Software in the environment panel |
| `hardware` | Device the results were measured on |
| `environment` | Optional groups of details about the measurement machine, shown in a collapsible panel on the app's page; for example GPU, interconnect, CPU, host memory and software versions |
| `performance` | Metrics shown on the card, each with a `key`, a `value` and an optional `description` shown on hover |

### `index.md`

The app's page, usually its README. It typically covers what the app computes, the model and where it comes from, the results and how they were measured, implementation details such as the CKKS configuration and packing, and how to run it.

## Submit

1. Fork [visualDust/fhelium](https://github.com/visualDust/fhelium).
2. Add `docs/gallery/<app>/` with the files above. To preview the page, run `npm install` and `npm run dev` in `docs/`.
3. Open a pull request.
