# Run Nomikos on your own computer

The `nomikos` program (package `nomikos-inference`) segments and transcribes
manuscript page images on your computer. Use it offline on your own images, or
link it to your account at [app.nomikos.app](https://app.nomikos.app) so the
editor's jobs run on your computer instead of in the cloud.

## Install

Open a terminal (Terminal on macOS, PowerShell on Windows). Nomikos runs on
Python 3.11 or 3.12; `uv` sets that up for you.

1. Install `uv` on macOS or Linux (on Windows, follow the
   [uv installation page](https://docs.astral.sh/uv/getting-started/installation/)):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Then close the terminal and open a new one.

2. Install Nomikos (or `pipx install nomikos-inference` if you use `pipx`):

   ```bash
   uv tool install nomikos-inference
   ```

3. Check it:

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
   greek-calamari-v1     transcribe  no
   armenian-calamari-v1  transcribe  no
   coptic-calamari-v1    transcribe  no
   blla-segment          segment     no
   ppocr-segment         segment     no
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

   The line count and time depend on your page. Each image gives two files:
   `page1.xml` is PAGE XML (regions, line outlines, baselines, text and reading
   order) that other transcription tools can open, and `page1.txt` is plain
   text with one line per line on the page.

### Options

- Name several images at once: `nomikos transcribe page1.jpg page2.png --model greek-calamari-v1 --out results/`.
- Images must be jpg, png or tif. Convert a PDF to images first.
- Without `--out`, results go next to each image.
- Add `--segmenter ppocr-segment` to use the other segmenter.
- Models live in `~/.nomikos/hf/cache`. Set `HF_CACHE_ROOT` to use another folder.
- For a computer with no internet, download on another computer and copy the
  whole cache folder across (a USB stick works). Keep its layout, or point
  `HF_CACHE_ROOT` at the copy.

Use from Python and more detail: the
[`nomikos-inference` README](../../nomikos_inference/README.md#run-on-your-own-images-offline).

## Run platform jobs

You need an account at [app.nomikos.app](https://app.nomikos.app).

### Pair

You pair each computer once; `nomikos pair` on a paired computer reports the
existing pairing.

1. Sign in at [app.nomikos.app](https://app.nomikos.app) with **your own
   account**.

2. Run:

   ```bash
   nomikos pair
   ```

   ```text
   Pairing Lab laptop with https://api.nomikos.app

   Open this link and approve the request:

     <a link to app.nomikos.app>

   Confirmation code:

     <code>

   The page must show this exact code. If it shows a different one, close it and approve nothing: the request came from somewhere else, not from here.
   ```

   Your browser opens on the link. If it does not, copy the link into it.

3. The page asks "Approve this computer?" and shows a code. Press Approve
   **only if the code matches the terminal**. Otherwise press Deny.

4. The terminal shows:

   ```text
   Paired.

   Account        you@example.org
   Device         Lab laptop
   Device id      <device id>
   Credential     /Users/you/.nomikos/device.json (0600, owner-only)
   Token expires  <date and time>

   Run nomikos run to start taking work, or remove this machine from your account settings to revoke it.
   ```

   Check that **Account** is yours. The pairing lasts 180 days, then you pair
   again.

Name the computer with `nomikos pair --name "Lab laptop"`. Over SSH no browser
opens, and `nomikos pair --no-browser` does the same anywhere: open the printed
link on any computer where you are signed in.

### Run

```bash
nomikos run
```

```text
nomikos run 0.4.2

Platform  https://api.nomikos.app
Claiming  local work for you@example.org
```

Leave the terminal open. It takes pages from your jobs one at a time until you
stop it.

### Check

In the page editor's settings, tick "Use my computer when it is available".
The editor then says either "The agent is running on this computer." or "The
agent is not running on this computer, so jobs go to the cloud." Each job
reports where it ran ("Running on your computer." or "Ran in the cloud."). If
your computer is off, the work goes to the cloud and nothing fails.

### Stop

Press **Ctrl+C** in the `nomikos run` terminal. It prints a count:

```text
Stopped. 3 pages done, 0 failed.
```

New jobs go to the cloud until you start `nomikos run` again.

### Remove a computer

In Settings, Devices ("Computers allowed to run jobs on your account"), press
**Revoke** next to the computer. It can no longer take jobs. Tick "Show
revoked" to see removed computers.

## Update

```bash
uv tool upgrade nomikos-inference
```

With `pipx`: `pipx upgrade nomikos-inference`. Check with `nomikos --version`.
`nomikos run` tells you when a newer version is out and refuses to start when
the platform needs one.

## Troubleshooting

**``https://api.nomikos.app does not accept this machine's credential. Run `nomikos pair` to authorise it again.``**

Usually the pairing was approved while the browser was signed in to another
account, or the computer was revoked.

1. Sign in as yourself, open Settings, Devices, and revoke old entries for this
   computer.
2. Run `nomikos pair --force`.
3. Approve while signed in as yourself and check that **Account** in the
   terminal is yours.

**`This machine's device token has expired.`**

The 180 days are over. Run `nomikos pair --force`.

**`nomikos run` stops and says to upgrade**

The platform needs a newer version. The message names it and ends in "then run this again." Run:

```bash
uv tool upgrade nomikos-inference
```

**`nomikos transcribe: model 'blla-segment' is not downloaded. run: nomikos fetch blla-segment`**

`transcribe` never downloads. Run the named command while online, here
`nomikos fetch blla-segment`. Transcription models work the same way.

**`command not found: nomikos`**

Open a new terminal so it picks up the install.

## Privacy

Offline use sends nothing anywhere; images and results stay on your computer.
When paired, the program opens no port and accepts no outside connection. It
asks the platform for a page, downloads that one image through a short-lived
signed link, runs the model and sends the result back. Page images are stored
on the platform either way: pairing changes only where the model runs. Models
are cached in `~/.nomikos/hf/cache`, and the pairing credential is
`~/.nomikos/device.json`, readable only by you.

## Developers

To pair with a platform on your own computer, set `NOMIKOS_API_URL`:

```bash
NOMIKOS_API_URL=http://localhost:8000 nomikos pair
NOMIKOS_API_URL=http://localhost:8000 nomikos run
```

See [Local inference agent](using-and-hosting.md#local-inference-agent).

Back to [guides](README.md).
