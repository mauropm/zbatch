#!/usr/bin/env python3
"""Live security check for zbatch (acceptance criteria 8 & 9).

Starts the real image server + a real Cloudflare quick tunnel, then proves
through the PUBLIC URL that:

* legitimate tokenised image access works;
* missing/wrong tokens are rejected (401);
* path-traversal payloads cannot reach files outside input/ (including the
  .env with the RunPod API key);
* the output directory is unreachable;
* no credential appears in the tunnel URL.

Usage:  .venv/bin/python scripts/live_security_check.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from zbatch.config import load_secrets
from zbatch.imageserver import LocalImageServer
from zbatch.tunnel import CloudflareTunnel, validate_public_url

ROOT = Path(__file__).resolve().parent.parent


async def main() -> int:
    input_dir = ROOT / "input"
    credentials = load_secrets()

    server = LocalImageServer(input_dir, port=0)
    server.start()
    tunnel = CloudflareTunnel(server.port, startup_timeout=90.0)
    results: list[tuple[str, bool]] = []
    try:
        public = validate_public_url(await tunnel.start())
        print(f"tunnel: {public}")
        print(f"serving: {input_dir}")

        if not await tunnel.verify("/health", timeout=20.0, dns_wait=120.0):
            print("FAIL: tunnel verification failed — cannot run checks")
            return 1

        token = server.token
        async with httpx.AsyncClient(timeout=30.0) as client:
            # 1. legitimate access works
            r = await client.get(f"{public}/images/img-01.png?token={token}")
            results.append(
                (
                    "legitimate tokenised image -> 200 image/png",
                    r.status_code == 200
                    and r.headers.get("content-type", "").startswith("image/"),
                )
            )

            # 2. authentication enforced
            r = await client.get(f"{public}/images/img-01.png")
            results.append(("no token -> 401", r.status_code == 401))
            r = await client.get(f"{public}/images/img-01.png?token=wrong-token")
            results.append(("wrong token -> 401", r.status_code == 401))

            # 3. path traversal cannot escape input/ (encoded so the client
            #    does not normalise the URL before sending)
            traversal_payloads = [
                "..%2f.env",
                "%2e%2e%2f.env",
                "..%2f..%2f.env",
                "%2e%2e%2finput%2f..%2f.env",
                "..%5c.env",
                "%2e%2e%5c.env",
                "....//....//.env",
                "..%2foutput%2fmanifest.json",
            ]
            for payload in traversal_payloads:
                r = await client.get(f"{public}/images/{payload}?token={token}")
                blocked = r.status_code != 200 and b"rpa_" not in r.content
                results.append((f"traversal {payload!r} blocked", blocked))

            # 4. sensitive files are not servable even by name
            for name in (".env", "manifest.json", "zbatch.log"):
                r = await client.get(f"{public}/images/{name}?token={token}")
                results.append((f"{name} not servable", r.status_code != 200))

            # 5. output directory (outside input/) is unreachable
            r = await client.get(f"{public}/images/img-01_zimage.png?token={token}")
            results.append(
                (
                    "output file not in input/ -> 404",
                    r.status_code == 404,
                )
            )

        # 6. credentials never appear in the public URL
        results.append(
            (
                "RunPod API key not in tunnel URL",
                credentials.runpod_api_key not in public,
            )
        )
        results.append(("image token != API key", token != credentials.runpod_api_key))

        print()
        all_ok = True
        for name, ok in results:
            print(f"  {'PASS' if ok else 'FAIL'}: {name}")
            all_ok = all_ok and ok
        print()
        print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
        return 0 if all_ok else 1
    finally:
        await tunnel.stop()
        server.stop()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
