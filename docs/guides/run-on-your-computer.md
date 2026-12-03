# Run Nomikos on your own computer

This guide is for researchers. It needs no programming background: you type a
few commands into a terminal, and the guide shows what you should see after
each one.

There are two ways to use Nomikos on your own computer:

- **Offline, on your own images.** Download the models once, then segment and
  transcribe page images with no network at all. Nothing is uploaded anywhere.
- **For the platform.** Link your computer to your account at
  [app.nomikos.app](https://app.nomikos.app). Segmentation and transcription
  jobs you start in the editor then run on your computer instead of in the
  cloud.

Both use the same program, `nomikos`, from the package `nomikos-inference`.

## Install

You need a terminal: **Terminal** on macOS, **PowerShell** on Windows, any
terminal on Linux. The program runs on Python 3.11 or 3.12; the installer below
takes care of that.

1. Install `uv`, the tool that installs Nomikos. On macOS and Linux:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   On Windows, follow the
   [uv installation page](https://docs.astral.sh/uv/getting-started/installation/).
   Close the terminal and open a new one afterwards.

2. Install Nomikos:

   ```bash
   uv tool install nomikos-inference
   ```

   If you already use `pipx`, `pipx install nomikos-inference` does the same.

3. Check that it worked:

   ```bash
   nomikos --version
   ```

   What you see:

   ```text
   nomikos 0.4.2
   ```

## Use it offline on your own images

1. While you are online, see which models exist:

   ```bash
   nomikos fetch --list
   ```

   What you see (before anything is downloaded):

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

2. Download a segmenter (it finds the lines on the page) and the transcription
   model for your script:

   ```bash
   nomikos fetch blla-segment greek-calamari-v1
   ```

   Or download everything at once, about 266 MB:

   ```bash
   nomikos fetch --all
   ```

   Which model to pick:

   | Script   | Transcription model                         | Download        |
   | -------- | ------------------------------------------- | --------------- |
   | Greek    | `greek-calamari-v1`                         | 20 MB           |
   | Armenian | `armenian-calamari-v1`                      | 19 MB           |
   | Syriac   | `syriac-calamari-v2` or `syriac-ppocr-v1`   | 19 MB or 121 MB |
   | Coptic   | `coptic-calamari-v1`                        | 19 MB           |

   | Segmenter       | Notes             | Download |
   | --------------- | ----------------- | -------- |
   | `blla-segment`  | the default       | 10 MB    |
   | `ppocr-segment` | the other choice  | 59 MB    |

3. Transcribe. From here on no network is needed:

   ```bash
   nomikos transcribe page1.jpg --model greek-calamari-v1 --out results/
   ```

   What you see (the line count and time depend on your page):

   ```text
   page1.jpg: 54 lines, 8.7s -> results/page1.xml, results/page1.txt
   ```

   For each image you get two files in `results/`:

   - `page1.xml`: PAGE XML, with regions, line outlines, baselines, the text
     and the reading order. Other transcription tools can open it.
   - `page1.txt`: plain text, one line per line on the page.

Good to know:

- You can name several images at once: `nomikos transcribe page1.jpg page2.png
  --model greek-calamari-v1 --out results/`.
- Images must be jpg, png or tif. Convert a PDF to images first.
- Without `--out`, the results go next to each image.
- To use the other segmenter, add `--segmenter ppocr-segment`.
- Models are kept in `~/.nomikos/hf/cache` (the folder `.nomikos` in your home
  folder). To use another folder, set `HF_CACHE_ROOT`.
- **No internet on the computer you want to use?** Download on another
  computer, then copy the whole cache folder across on a USB stick. Keep its
  layout, or point `HF_CACHE_ROOT` at the copy.

More detail, including use from Python, is in the
[`nomikos-inference` README](../../nomikos_inference/README.md#run-on-your-own-images-offline).

## Let your computer do the platform's work

You need an account at [app.nomikos.app](https://app.nomikos.app) and the
install above.

### Pair: link this computer to your account

1. Sign in at [app.nomikos.app](https://app.nomikos.app) **with your own
   account** in your browser.

2. In the terminal:

   ```bash
   nomikos pair
   ```

   What you see:

   ```text
   Pairing Lab laptop with https://api.nomikos.app

   Open this link and approve the request:

     <a link to app.nomikos.app>

   Confirmation code:

     <code>

   The page must show this exact code. If it shows a different one, close it and approve nothing: the request came from somewhere else, not from here.
   ```

   It opens your browser on that link, then waits. If no browser opens, copy
   the link into your browser yourself.

3. The page reads **Approve this computer?** and shows a code. **Compare it
   with the code in your terminal.** Press **Approve** only if they are the
   same. If they differ, press **Deny**.

4. The page then says the computer is paired, and the terminal shows:

   ```text
   Paired.

   Account        you@example.org
   Device         Lab laptop
   Device id      <device id>
   Credential     /Users/you/.nomikos/device.json (0600, owner-only)
   Token expires  <date and time>

   Run nomikos run to start taking work, or remove this machine from your account settings to revoke it.
   ```

   Check that **Account** is your own. The pairing lasts 180 days; after that,
   pair again.

You only pair once per computer. Running `nomikos pair` again on a paired
computer just reports the existing pairing.

To name the computer yourself, use `nomikos pair --name "Lab laptop"`. On a
computer you reach over SSH, no browser opens; `nomikos pair --no-browser`
forces that anywhere. Open the printed link on any computer where you are
signed in.

### Run: take jobs

```bash
nomikos run
```

What you see:

```text
nomikos run 0.4.2

Platform  https://api.nomikos.app
Claiming  local work for you@example.org
```

Leave this terminal open. It takes pages from your jobs one at a time until you
stop it.

### Check: is the platform using your computer?

In the page editor, open the editor settings and tick **Use my computer when it
is available**. The editor then shows one of two lines:

- **The agent is running on this computer.**
- **The agent is not running on this computer, so jobs go to the cloud.**

Each job says which one it used, for example "Running on your computer." or
"Ran in the cloud." Nothing fails when your computer is off: the work goes
to the cloud instead.

### Stop

Press **Ctrl+C** in the terminal that runs `nomikos run`. It finishes by
printing how many pages it did, for example:

```text
Stopped. 3 pages done, 0 failed.
```

New jobs then go to the cloud until you start `nomikos run` again.

### Remove a computer

Go to **Settings**, **Devices** ("Computers allowed to run jobs on your
account") and press **Revoke** next to the computer. It can no longer take
jobs. Tick **Show revoked** to see removed computers.

## Updating

```bash
uv tool upgrade nomikos-inference
```

(With `pipx`: `pipx upgrade nomikos-inference`.) Then check with
`nomikos --version`. `nomikos run` tells you when a newer version is out, and
refuses to start when the platform needs a newer one (see below).

## Troubleshooting

**``https://api.nomikos.app does not accept this machine's credential. Run `nomikos pair` to authorise it again.``**

The platform no longer accepts this computer. Usually the pairing was approved
while the browser was signed in to a different account, or the computer was
revoked. To fix it:

1. Sign in as yourself and open **Settings**, **Devices**. Revoke any entries
   for this computer that you no longer use.
2. Run `nomikos pair --force`.
3. Approve the request while signed in as yourself, and check that **Account**
   in the terminal is your own.

**`This machine's device token has expired.`**

The 180 days are over. Run `nomikos pair --force`.

**`nomikos run` stops and says to upgrade**

The platform needs a newer version. The message names the version it needs and
the command, ending in "then run this again." Run:

```bash
uv tool upgrade nomikos-inference
```

**`nomikos transcribe: model 'blla-segment' is not downloaded. run: nomikos fetch blla-segment`**

`transcribe` never downloads anything. Run the command it names while you are
online, here `nomikos fetch blla-segment`. The same goes for transcription
models.

**The terminal says `command not found: nomikos`**

Close the terminal and open a new one, so it picks up the install.

## Privacy

- **Offline use** sends nothing anywhere. Your images and results stay on your
  computer.
- **When paired**, the program opens no port and accepts no connection from
  outside. It asks the platform for a page, downloads that one page image
  through a short-lived signed link, runs the model, and sends the result back.
- The page images are stored on the platform either way; pairing changes only
  where the model runs.
- Models stay cached on your computer in `~/.nomikos/hf/cache`. The pairing
  credential is the file `~/.nomikos/device.json`, readable only by you.

## For developers: a local development stack

To pair with a platform running on your own computer instead of
app.nomikos.app, set `NOMIKOS_API_URL`:

```bash
NOMIKOS_API_URL=http://localhost:8000 nomikos pair
NOMIKOS_API_URL=http://localhost:8000 nomikos run
```

See [Local inference agent](using-and-hosting.md#local-inference-agent) in the
use and hosting guide.

Back to [guides](README.md).
