# Plugins

Plugins are separately installable Python packages that build on FHElium and live in this repository's uv workspace. Each plugin has its own `pyproject.toml`, version, and documentation, and depends on the `fhelium` package rather than on its internal modules.

| Plugin | Package | Status | Purpose |
| --- | --- | --- | --- |
| [`heir`](heir/README.md) | `fhelium-heir` | Experimental | Translates CKKS programs compiled by HEIR into FHElium Python modules. |
| [`mpc`](mpc/README.md) | `fhelium-mpc` | Experimental | Multiparty and threshold CKKS: collective key generation, threshold decryption, public-key switching, and collective refresh. |

In the developer environment, `uv sync` installs the workspace plugins in editable mode together with FHElium.
