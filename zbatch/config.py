"""Constants, credential loading and option validation.

Credentials (``RUNPOD_API_KEY``, ``NGROK_AUTHTOKEN``) are read from the
process environment first, then from a ``.env`` file (explicit ``--env-file``,
else the project root, else the current working directory).  Values are never
logged; :mod:`zbatch.logsetup` redacts them from every record.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- image formats -----------------------------------------------------------

SUPPORTED_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})

EXTENSION_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

#: ``--format`` value -> file extension used for the generated image.
FORMAT_EXTENSIONS = {"png": ".png", "jpeg": ".jpg", "webp": ".webp"}

# --- RunPod z-image-turbo contract -------------------------------------------
# Source: https://docs.runpod.io/model-apis/models/z-image-turbo (read 2026-12-18)

RUNPOD_BASE_URL = "https://api.runpod.ai/v2/z-image-turbo"

#: Documented flat price per generated image, USD.  Used for dry-run estimates
#: and only as a fallback when an API response omits ``output.cost``.
PRICE_PER_IMAGE_USD = 0.005

#: ``input.size`` options accepted by the endpoint (docs, 2026-12-18).
VALID_SIZES = (
    "512*512",
    "768*768",
    "1024*1024",
    "1280*1280",
    "1024*768",
    "768*1024",
    "1280*720",
    "720*1280",
)
DEFAULT_SIZE = "1024*1024"
DEFAULT_STRENGTH = 0.75
DEFAULT_SEED = -1
DEFAULT_FORMAT = "png"
DEFAULT_CONCURRENCY = 3
DEFAULT_RETRIES = 3


class ConfigError(RuntimeError):
    """Raised when configuration or credentials are missing or invalid."""


@dataclass(frozen=True)
class Secrets:
    """The credentials the pipeline needs.  Never log or repr these.

    ``ngrok_authtoken`` is only required when using ``--tunnel ngrok``; the
    default Cloudflare quick tunnel needs no account or token.
    """

    runpod_api_key: str
    ngrok_authtoken: str | None = None

    def __repr__(self) -> str:  # pragma: no cover - defensive
        return (
            "Secrets(runpod_api_key=<redacted>, "
            f"ngrok_authtoken={'<redacted>' if self.ngrok_authtoken else None})"
        )


def _env_candidates(env_file: Path | None) -> list[Path]:
    candidates: list[Path] = []
    if env_file is not None:
        candidates.append(env_file)
    candidates.append(PROJECT_ROOT / ".env")
    candidates.append(Path.cwd() / ".env")
    # de-duplicate while preserving order
    seen: set[Path] = set()
    ordered: list[Path] = []
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            ordered.append(resolved)
    return ordered


def load_secrets(env_file: Path | None = None) -> Secrets:
    """Load and validate credentials.

    Real environment variables take precedence over ``.env`` values.
    ``RUNPOD_API_KEY`` is always required; ``NGROK_AUTHTOKEN`` only when the
    ngrok tunnel provider is used.  Raises :class:`ConfigError` listing every
    missing required variable.
    """
    for path in _env_candidates(env_file):
        if path.is_file():
            # override=False: an already-exported env var wins over the file.
            load_dotenv(path, override=False)
            break

    runpod_api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    ngrok_authtoken = os.environ.get("NGROK_AUTHTOKEN", "").strip() or None

    if not runpod_api_key:
        raise ConfigError(
            "missing required credential: RUNPOD_API_KEY. "
            "Copy .env.example to .env and fill in the values, or export it "
            "in the environment."
        )
    return Secrets(runpod_api_key=runpod_api_key, ngrok_authtoken=ngrok_authtoken)


def validate_options(
    *,
    strength: float,
    size: str,
    seed: int,
    output_format: str,
    concurrency: int,
    retries: int,
) -> None:
    """Fail fast on option values the endpoint would reject anyway."""
    if not 0.0 <= strength <= 1.0:
        raise ConfigError(f"--strength must be between 0.0 and 1.0, got {strength}")
    if size not in VALID_SIZES:
        raise ConfigError(
            f"--size must be one of {', '.join(VALID_SIZES)}, got {size!r}"
        )
    if seed < -1:
        raise ConfigError(f"--seed must be -1 (random) or a positive integer, got {seed}")
    if output_format not in FORMAT_EXTENSIONS:
        raise ConfigError(
            f"--format must be one of {', '.join(sorted(FORMAT_EXTENSIONS))}, "
            f"got {output_format!r}"
        )
    if concurrency < 1:
        raise ConfigError(f"--concurrency must be at least 1, got {concurrency}")
    if retries < 0:
        raise ConfigError(f"--retries cannot be negative, got {retries}")
