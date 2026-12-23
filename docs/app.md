# The desktop app

One small Rust program (`packaging/launcher`) is the installer and the launcher in one, on
Windows, macOS and Linux. Its window shows a page styled like the app in the system web view
(WebView2, WKWebView or WebKitGTK).

| System | Download | Installs to | Opens from |
| --- | --- | --- | --- |
| Windows | `Urakatsu-Setup-<version>.exe` | `%LOCALAPPDATA%\Programs\Urakatsu` | the Start menu, and a desktop shortcut if you want one |
| macOS (Apple silicon) | `Urakatsu-<version>-macos-arm64.dmg` | `~/Applications/Urakatsu.app` | the Applications folder, Launchpad and Spotlight |
| Linux (x86-64) | `Urakatsu-<version>-linux-x86_64.tar.gz` | `~/.local/share/urakatsu` | the applications menu, and a desktop entry if you want one |

## What setup does

- **Installs per user**, without administrator rights. On Windows it adds an "Installed apps"
  entry; on Linux the menu entry has an Uninstall action.
- **Finds earlier installs.** An installed version turns setup into Update (or Reinstall).
  Data folders other installs left (the saved data folder, `~/.urakatsu`, and `Urakatsu` or
  `.urakatsu` at the top of each local drive or mounted volume) are listed with their projects
  and models, ready to reuse.
- **Lets you choose the data folder** and the **models folder** (written to the data folder's
  `storage.json`, as Settings, then Pipeline, then Storage does). Setup shows how many models a
  folder already holds, and Urakatsu uses them as they are. Windows saves the data folder as
  the user's `URAKATSU_HOME`; macOS and Linux save it in `~/.config/urakatsu/home`, which
  `urakatsu serve` reads too.

The macOS app is ad-hoc signed but not notarized, so macOS asks once before its first start
(System Settings, then Privacy & Security, then Open Anyway). On Linux the window needs
WebKitGTK 4.1 (`libwebkit2gtk-4.1-0`), which desktop installs of current distributions have.

### The Linux install command

`curl -fsSL https://urakatsu.com/install.sh | sh` runs `packaging/install.sh`, which each release
carries; the site's `/install.sh` redirects to the latest release's copy. It finds the release's
tarball with GitHub's API, checks its SHA-256, extracts it under `~/.cache` (`/tmp` is often
noexec), and runs the setup above. It stops first on anything the setup could not survive: another
system or architecture, root, no display, or a missing library. WebKitGTK is one of those, and so
are the libraries the app's Qt window takes from the system (`libxcb-cursor` is the one desktops
tend to lack); the script prints the one command that installs them on apt, dnf, pacman or zypper
systems, and never runs `sudo` itself. `--nightly` takes the nightly build; `--quiet` passes
`--quiet` to setup, which uses the default folders. Only Windows installs its own updates, so on Linux running
the command again is the update.

## The app environment

- The environment lives in `URAKATSU_HOME/app`: the newest uv (SHA-256 checked), a uv-managed
  Python 3.14, and the Urakatsu wheel embedded in the launcher, with its dependencies. It is
  rebuilt only when that wheel changes, so normal starts are instant.
- The Python install stays in the install folder, because uv's version links need a filesystem
  that holds them (not exFAT or FAT). On an exFAT or FAT data drive the environment also goes
  next to the app, because unpacking thousands of files there is very slow.
- The first start opens the app window (`python -m urakatsu.desktop`, pywebview; its Qt backend
  on Linux) and installs the PyTorch build for the GPU, with progress in the window
  (`urakatsu/desktop/gpu_setup.py`): the newest CUDA build the NVIDIA driver supports, AMD's
  ROCm build with the device libraries for the GPU's ISA, Intel's XPU build for Arc graphics,
  or the CPU build (which runs on Apple silicon's GPU through MPS). ONNX Runtime comes with
  CUDA for NVIDIA and with DirectML for any other GPU on Windows.

## Network server

The app window talks to a private server on `127.0.0.1`. Settings, About, Network server shares
the same workspace on another address too, like LM Studio's local server
(`urakatsu/service/network.py`): for a phone or another computer, or a script calling the API.

- **Reachable from:** this computer only (`127.0.0.1`), or the local network (`0.0.0.0`).
  Settings lists every address it answers on.
- **Port:** 8686 by default.
- **API key:** when required, API and gRPC-web calls send `Authorization: Bearer <key>` or
  `X-API-Key: <key>`. A browser opens `http://<address>:<port>/?key=<key>` once; the key is
  kept in a cookie.
- **CORS origins:** the web pages allowed to call it from a browser; none by default, `*` for any.
- **Share the workspace UI:** off shares the API only (`/api/v1`, docs at `/api/docs`).
- **Start with Urakatsu** starts it whenever the app (or `urakatsu serve`) starts.

The settings live in `URAKATSU_HOME/server.json`, and can only be changed from this computer:
the network server never serves `/api/v1/server`.

## Command-line options

| Option | Effect |
| --- | --- |
| `--uninstall` | Removes the app, and optionally your projects and models (what "Installed apps" runs on Windows) |
| `--quiet` | No window: installs without asking, or uninstalls keeping your data |
| `--dump-state <file>` | Writes what setup detected (installs, data folders, models) as JSON, for diagnosing |

`python -m urakatsu.desktop --background` starts the app minimized, or does nothing when it is
already open; the wake task of a scheduled automation runs it ([Automations](automations.md)).

## Image formats

Pages import from PNG, JPEG, WebP, BMP, GIF, TIFF, **AVIF** and **JPEG XL** (`.avif`, `.jxl`),
loose, in folders and inside ZIP or CBZ archives. AVIF and JPEG XL pages are stored as PNG, since
the editor and the models read pixels, not codecs.

Exports write pages as PNG by default. A page's export menu also offers JPEG, WebP, AVIF and
JPEG XL, and a chapter or a page selection can export **AVIF images (.zip)** or **JPEG XL images
(.zip)**. Over the HTTP API the export routes take `image=png|jpeg|webp|avif|jxl` and
`quality=1..100` (default 90, as for JPEG and WebP; PNG ignores it, JPEG XL at 100 is lossless),
and `GET /api/v1/projects/{id}/pages/{page}/export?format=avif` exports one page.

AVIF is built into Pillow (11.3 or later). JPEG XL uses the `pillow-jxl-plugin` package, loaded
the first time a `.jxl` page is read or written; without it only JPEG XL fails, with a message
saying so.

## Assistant on a coding-agent subscription

Besides ChatGPT sign-in and API keys, the assistant's model picker lists the models of the
coding-agent CLIs installed on this machine, billed to their own subscription:

| Agent | Command Urakatsu starts | Sign in |
| --- | --- | --- |
| Claude | `claude-agent-acp`, else `npx -y @agentclientprotocol/claude-agent-acp` (needs `claude`) | `claude`, then `/login` |
| OpenCode | `opencode acp` | `opencode auth login` |
| GitHub Copilot | `copilot --acp` | `copilot`, then `/login` |
| Antigravity | `agy acp` | `agy`, with Google |
| Muse Code | `muse acp`, limited to Urakatsu's tools | `muse login` |

They are driven over the Agent Client Protocol, as Orca does. Each CLI runs its own model loop
and reaches Urakatsu's tools through a loopback MCP server (a stdio bridge,
`python -m urakatsu.agents.mcp_stdio`, for CLIs without HTTP MCP), so the turn's access level
still applies. The CLI's own shell, file and edit tools are refused, and it runs in the empty
folder `~/.urakatsu/agents/cli-workspace`. `GET /api/v1/agent/subscriptions` reports which CLIs
are installed and why one lists no models.

## Building it

```bash
python packaging/build.py
```

This builds the web UI, packs it into the Urakatsu wheel, compiles the launcher with the wheel
embedded, and packages it for the system it runs on into `dist/`: the setup exe on Windows,
`Urakatsu.app` on a disk image on macOS, the binary in a tarball on Linux. It needs Node.js and
Rust, and on Linux `libwebkit2gtk-4.1-dev` and `libgtk-3-dev`. GitHub builds all three on every
change ([CI and releases](releases.md)).

The per-system parts of the launcher (install location, shortcuts, registration, processes,
dialogs) are in `packaging/launcher/src/platform/`; everything else is shared.

The app icon is designed in Figma and exported to `docs/images/icon.png`;
`python packaging/make_icon.py` rebuilds the `.ico`, `.icns` and `.png` files from it.
