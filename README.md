# zbatch — batch image-to-image with RunPod Z-Image Turbo

A local Python application that batch-transforms reference images using
RunPod's hosted **Z-Image Turbo** Model API ($0.005/image).

```
input images ──> localhost image server (token-authenticated, FastAPI)
                      │
                      ▼
     Cloudflare quick tunnel (default)  ──>  RunPod z-image-turbo /runsync
     or ngrok (--tunnel ngrok)                    │  (image-to-image per image)
                                                  ▼
output/  <──  downloaded results  <──  output.result URL (expires in 7 days)
   ├── {stem}_zimage.png     generated image
   ├── {stem}_zimage.json    per-job metadata
   ├── manifest.json         batch manifest (resume support)
   └── zbatch.log            structured JSON-lines log (credentials redacted)
```

> **Recommended: the default Cloudflare tunnel.** It requires **no login, no
> account, and no API key** — install `cloudflared` and it just works, exposing
> your localhost server through a free random `https://<random>.trycloudflare.com`
> URL. ngrok (opt-in via `--tunnel ngrok`) needs a free account and an
> authtoken, so only switch to it if you need ngrok-specific features (stable
> domains, request inspection, etc.).

## How it works

1. **Selection** — `--count all|N` or `--files a.png,b.jpg` picks images from
   the input directory (PNG/JPEG/WEBP only).
2. **Image server** — a FastAPI app binds to `127.0.0.1` only and serves
   `/images/{filename}?token=…` from the input directory. The token is random
   per run; filenames are validated (no separators, no `..`, supported
   extension) and the resolved path must stay inside the input directory
   (symlink escapes are blocked). Nothing else is mounted — output, logs and
   `.env` are unreachable by construction.
3. **Tunnel** — a tunnel agent is started as a subprocess. The default is a
   **Cloudflare quick tunnel** (`cloudflared tunnel --url …`): free, no
   account or authtoken, random `https://<random>.trycloudflare.com` URL
   parsed from the agent output. `--tunnel ngrok` uses ngrok instead (URL read
   from the ngrok local agent API on `127.0.0.1:4040`, authtoken passed via
   environment, never argv). The tunnel is **verified end to end before any
   billable call**: wait for the hostname to appear in public DNS via
   DNS-over-HTTPS (quick-tunnel hostnames take ~30 s to propagate, and local
   resolvers may cache the pre-registration NXDOMAIN for minutes), then an
   HTTPS check through the edge using the resolved IP with proper SNI —
   bypassing local DNS entirely, since the RunPod worker resolves from its own
   network.
4. **Generation** — each image is submitted independently to
   `POST https://api.runpod.ai/v2/z-image-turbo/runsync` with
   `input.{prompt,image,size,strength,seed,output_format,enable_safety_checker}`.
   Transient failures (429/5xx/timeouts) retry with exponential backoff +
   jitter, honouring `Retry-After`. If `/runsync` returns before the job
   finishes (cold start), the client polls `/status/{id}` until terminal.
5. **Download & record** — the generated image URL (expires after 7 days) is
   downloaded immediately, validated with Pillow, saved atomically, and
   recorded in the manifest + per-job metadata. Cost and execution time come
   from the API response (`output.cost`, `delayTime`, `executionTime`).
6. **Resume** — the manifest is persisted after every job. `--resume` skips
   images whose status is `completed` **and** whose output file still exists;
   everything else is regenerated. If `manifest.json` is missing or corrupt,
   completed jobs are reconstructed from the per-job metadata files (only
   when their prompt/parameters match and the output file exists), so a
   resume never re-bills finished work.

## Requirements

- Python 3.11+ (tested on 3.15)
- [cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)
  (`brew install cloudflared` on macOS) — default tunnel provider, free, no
  account needed
- ngrok (optional, `--tunnel ngrok`; `brew install ngrok`)
- A Runpod account with credits (pay-per-call, $0.005/image)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env:
#   RUNPOD_API_KEY   — https://console.runpod.io/user/credentials  (required)
#   NGROK_AUTHTOKEN  — only if using --tunnel ngrok (optional otherwise)
```

## Usage

```bash
# preview the plan (no credentials, no servers, no cost)
python zimage.py --input ./input --output ./output --prompt "..." --count all --dry-run

# the batch
python zimage.py --input ./input --output ./output \
    --prompt "convert to a watercolor painting" --count all

# a specific number / specific files
python zimage.py --input ./input --output ./output --prompt "..." --count 3
python zimage.py --input ./input --output ./output --prompt "..." --files img-01.png,img-02.png

# resume an interrupted batch (completed images are not regenerated)
python zimage.py --input ./input --output ./output --prompt "..." --count all --resume
```

### Options

| Option | Default | Description |
| --- | --- | --- |
| `--input` | *(required)* | directory with reference images |
| `--output` | *(required)* | directory for results, metadata, manifest, log |
| `--prompt` | *(required)* | natural-language transformation prompt |
| `--count` | `all` | `all` or a positive integer |
| `--files` | — | comma-separated filenames (overrides `--count`) |
| `--strength` | `0.75` | image-to-image strength, 0.0–1.0 |
| `--size` | `1024*1024` | one of `512*512`, `768*768`, `1024*1024`, `1280*1280`, `1024*768`, `768*1024`, `1280*720`, `720*1280` |
| `--seed` | `-1` | `-1` = random |
| `--format` | `png` | `png`, `jpeg`, `webp` (output extension follows) |
| `--concurrency` | `3` | parallel RunPod requests |
| `--retries` | `3` | retries per failed request (exponential backoff) |
| `--dry-run` | off | show the plan without calling RunPod |
| `--resume` | off | skip already-completed images |
| `--tunnel` | `cloudflare` | `cloudflare` (free quick tunnel, no account) or `ngrok` (needs `NGROK_AUTHTOKEN`) |
| `--port` | auto | local image server port |
| `--env-file` | `.env` | alternate credentials file |
| `--request-timeout` | `180` | seconds per RunPod HTTP request |
| `--job-timeout` | `600` | seconds per generation job (incl. polling) |

Exit codes: `0` success · `1` batch/job failures · `2` usage error · `130` interrupted.

## Output organization

For each source `photo.png` (with `--format png`):

- `output/photo_zimage.png` — the generated image
- `output/photo_zimage.json` — per-job metadata (job id, RunPod request id,
  worker, timings, cost, status, error)
- `output/manifest.json` — batch manifest: job ids, source images, prompt,
  parameters, RunPod request ids, durations, costs, output filenames,
  statuses, errors, plus totals
- `output/zbatch.log` — JSON-lines log (credentials redacted)

Note: two sources with the same stem (e.g. `photo.png` and `photo.jpg`) would
map to the same output name; zbatch refuses to start rather than silently
overwrite — rename one source if that happens.

## Security model

- **Credentials** live only in `.env` (gitignored) / the environment. The
  RunPod key is sent only as a `Bearer` header to `api.runpod.ai`; an ngrok
  authtoken (when used) only to the ngrok agent's environment. Neither is
  ever placed in a URL, the manifest, or a log — a redaction filter scrubs
  known secrets and secret-shaped patterns (`Bearer …`, `token=…`,
  `api_key=…`) from every log record, **including exception tracebacks and
  exception chains**, and the RunPod client additionally scrubs its own key
  from every error it raises. Tests assert non-leakage. The default
  Cloudflare quick tunnel requires no credentials at all.
- **Image serving** is restricted to the input directory, localhost-only,
  token-authenticated (constant-time compare), with strict filename
  validation and a resolved-path containment check. The per-run token is
  random and single-purpose; it appears only in the image URLs handed to
  RunPod.
- **URLs** are validated in both directions: the public tunnel URL must be
  http(s) without embedded credentials; generated-image downloads must be
  http(s), `image/*`, and size-capped.
- **Generated image URLs expire after 7 days** — results are downloaded
  immediately.

## API contract (verified 2026-12-18)

`POST https://api.runpod.ai/v2/z-image-turbo/runsync`,
`Authorization: Bearer $RUNPOD_API_KEY`, body `{"input": {...}}`:

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `input.prompt` | string | *(required)* | English or Chinese |
| `input.image` | string | — | URL → image-to-image mode |
| `input.size` | string | `1024*1024` | fixed option list |
| `input.strength` | number | `0.8` (zbatch: `0.75`) | 0.0–1.0 |
| `input.seed` | integer | `-1` | `-1` = random |
| `input.output_format` | string | `png` | `png`/`jpeg`/`webp` |
| `input.enable_safety_checker` | boolean | `true` | |

Response envelope: `id`, `status` (`IN_QUEUE`/`IN_PROGRESS`/`COMPLETED`/
`FAILED`/`CANCELLED`), `delayTime`, `executionTime`, `workerId`, `output`.
On `COMPLETED`, `output` carries the image URL (`result`, or `image_url` on
some endpoints — both accepted) and `cost` in USD. `/runsync` may return a
non-terminal status on cold start; the client then polls `/status/{id}`.
Source: https://docs.runpod.io/model-apis/models/z-image-turbo

## Development

```bash
source .venv/bin/activate
pytest            # 136 tests: unit + integration (RunPod fully mocked)
```

Test layout:

- `tests/test_selection.py` — selection rules
- `tests/test_imageserver.py` — auth, filename validation, traversal defence, uvicorn log propagation
- `tests/test_runpod.py` — request contract, retries/backoff, polling, parsing, redaction
- `tests/test_tunnel.py` — tunnel subprocess lifecycle (fake ngrok/cloudflared binaries), URL discovery, provider factory, URL validation
- `tests/test_manifest.py` — persistence, atomicity, resume semantics, metadata reconstruction
- `tests/test_logsetup.py` — credential redaction of messages, tracebacks, exception chains, third-party loggers
- `tests/test_integration.py` — end-to-end batch with mocked RunPod: submission, download, manifest, resume, corrupt-manifest recovery, credential non-leakage, CLI secret-registration wiring

## License

MIT — see [LICENSE](LICENSE).
