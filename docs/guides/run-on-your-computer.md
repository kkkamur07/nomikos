# Run Nomikos on your own computer

The `nomikos` program (package `nomikos-inference`) segments and transcribes
manuscript page images on your computer. Use it offline on your own images, or
link it to your account at [app.nomikos.app](https://app.nomikos.app) so the
editor's jobs run on your computer instead of in the cloud.

## Install

In a terminal (Terminal on macOS, PowerShell on Windows), install `uv`, which
also sets up Python 3.11 or 3.12. On Windows, follow the
[uv installation page](https://docs.astral.sh/uv/getting-started/installation/).
Open a new terminal afterwards.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Install Nomikos (or `pipx install nomikos-inference` if you use `pipx`):

```bash
uv tool install nomikos-inference
```

Check the install:

```bash
nomikos --version
```

```text
nomikos 0.4.2
```

## Transcribe offline

1. While online, list the models:

   ```bash
   nomikos fetch --list
   ```

   ```text
   model                 task        downloaded
   syriac-calamari-v2    transcribe  no
   syriac-ppocr-v1       transcribe  no
   ...
   ```

2. Download a segmenter (it finds the lines) and the model for your script:

   ```bash
   nomikos fetch blla-segment greek-calamari-v1
   ```

   Or download all of them (about 266 MB):

   ```bash
   nomikos fetch --all
   ```

   | Script   | Transcription model                       | Download        |
   | -------- | ----------------------------------------- | --------------- |
   | Greek    | `greek-calamari-v1`                       | 20 MB           |
   | Armenian | `armenian-calamari-v1`                    | 19 MB           |
   | Syriac   | `syriac-calamari-v2` or `syriac-ppocr-v1` | 19 MB or 121 MB |
   | Coptic   | `coptic-calamari-v1`                      | 19 MB           |

   Segmenters: `blla-segment` (the default, 10 MB) or `ppocr-segment` (59 MB).

3. Transcribe. This step needs no network:

   ```bash
   nomikos transcribe page1.jpg --model greek-calamari-v1 --out results/
   ```

   ```text
   page1.jpg: 54 lines, 8.7s -> results/page1.xml, results/page1.txt
   ```

   Line count and time vary by page. `page1.xml` is PAGE XML (regions, line
   outlines, baselines, text, reading order) for other transcription tools;
   `page1.txt` is plain text, one line per line on the page.

### Options

- Several images: `nomikos transcribe page1.jpg page2.png --model greek-calamari-v1 --out results/`.
- Images must be jpg, png or tif; convert a PDF to images first.
- Without `--out`, results go next to each image.
- `--segmenter ppocr-segment` uses the other segmenter.
- Models live in `~/.nomikos/hf/cache`; set `HF_CACHE_ROOT` for another folder.
- For a computer with no internet, download elsewhere and copy the whole cache
  folder across (a USB stick works), keeping its layout, or point `HF_CACHE_ROOT` at it.
- Python use and more: [`nomikos-inference` README](../../nomikos_inference/README.md#run-on-your-own-images-offline).

## Run platform jobs

### Pair

You pair each computer once; `nomikos pair` again reports the existing pairing.

1. Sign in at [app.nomikos.app](https://app.nomikos.app) with **your own
   account**, then run:

   ```bash
   nomikos pair
   ```

   ```text
   ...
     <a link to app.nomikos.app>
   ...
     <code>
   ...
   ```

   Your browser opens on the link; if not, copy it in.

2. The page asks "Approve this computer?" and shows a code. Press Approve
   **only if the code matches the terminal**. Otherwise press Deny.

3. The terminal shows:

   ```text
   Paired.
   ...
   Account        you@example.org
   ...
   ```

   Check that **Account** is yours. Pairing lasts 180 days, then pair again.

`--name "Lab laptop"` names the computer. Over SSH, or with `--no-browser`, no
browser opens: open the printed link on any computer where you are signed in.

### Run

```bash
nomikos run
```

```text
nomikos run 0.4.2

Platform  https://api.nomikos.app
Claiming  local work for you@example.org
```

Leave it open: it takes pages from your jobs one at a time. In the page
editor's settings, tick "Use my computer when it is available". The editor
says "The agent is running on this computer." or "The agent is not running on
this computer, so jobs go to the cloud." Each job says "Running on your
computer." or "Ran in the cloud." If your computer is off, jobs go to the cloud
instead, but only while a cloud worker is online; if none is, the editor
refuses the job with "No inference host is available right now: your computer
is not running the nomikos agent, and no cloud worker is online. Start the
agent and try again."

### Stop

Press **Ctrl+C**. New jobs go to the cloud until you run `nomikos run` again,
or are refused with "No inference host is available right now" if no cloud
worker is online.

```text
Stopped. 3 pages done, 0 failed.
```

### Remove a computer

Settings, Devices ("Computers allowed to run jobs on your account"), then
**Revoke**. Tick "Show revoked" to see removed computers.

## Update

```bash
uv tool upgrade nomikos-inference
```

With `pipx`: `pipx upgrade nomikos-inference`. Check with `nomikos --version`.
`nomikos run` says when a newer version is out and keeps working. When the
platform needs a newer version, `nomikos run` installs it first (with `pip`,
or `uv pip` for a `uv tool` install), replacing the installed program, then
restarts itself. If that install fails, it stops and says "Upgrade this agent
yourself and start it again:" followed by the command.

## Troubleshooting

**``https://api.nomikos.app does not accept this machine's credential. Run `nomikos pair` to authorise it again.``**

Usually approved under another account, or revoked. Signed in as yourself,
revoke old entries for this computer in Settings, Devices, run
`nomikos pair --force`, approve, and check that **Account** is yours.

**`This machine's device token has expired.`**

The 180 days are over. Run `nomikos pair --force`.

**`nomikos run` stops and says to upgrade**

The platform needs a newer version and the automatic upgrade could not
install it, or the platform raised its minimum while `nomikos run` was already
running. The message names the version and ends in "Upgrade this agent
yourself and start it again:" or "then run this again."

```bash
uv tool upgrade nomikos-inference
```

**`nomikos transcribe: model 'blla-segment' is not downloaded. run: nomikos fetch blla-segment`**

`transcribe` never downloads. Run the named command while online; the same
goes for transcription models.

**`command not found: nomikos`**

Open a new terminal so it picks up the install.

## Privacy

Offline use sends nothing anywhere. When paired, the program opens no port
and accepts no outside connection: it asks for a page, downloads that one image
through a short-lived signed link, runs the model and sends the result back.
Page images are on the platform either way; pairing changes only where the
model runs. The credential `~/.nomikos/device.json` is readable only by you.

## Developers

For a local platform, set `NOMIKOS_API_URL`:

```bash
NOMIKOS_API_URL=http://localhost:8000 nomikos pair
NOMIKOS_API_URL=http://localhost:8000 nomikos run
```

See [Local inference agent](using-and-hosting.md#local-inference-agent).

Back to [guides](README.md).
