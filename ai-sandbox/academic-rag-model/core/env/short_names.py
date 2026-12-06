"""Short output file and folder names.

Windows rejects full paths over 259 characters unless Git has `core.longpaths`
set, which a clone cannot inherit, so tracked paths are kept short here instead.
Readers keep accepting the older long names. `tools/guard_binaries.py` (R4)
enforces the overall limit.
"""
import hashlib
import os

DRIVER_STEM_LIMIT = 40
BOOK_NAME_LIMIT = 60

_CACHE_SUFFIX = "_pages_cache.json"
_DRIVER_SUFFIX = "_pages_driver.json"


def shorten(name: str, limit: int) -> str:
    """`name`, or when longer than `limit`, its start plus a code taken from the whole name."""
    if len(name) <= limit:
        return name
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    return f"{name[:limit - 9].rstrip(' ._-')}~{digest}"


def short_driver_path(cache_path: str) -> str:
    """The driver record name for a `<stem>_pages_cache.json` path. Never looks at the disk."""
    base = os.path.basename(cache_path)
    stem = base[:-len(_CACHE_SUFFIX)]
    return cache_path[:-len(base)] + shorten(stem, DRIVER_STEM_LIMIT) + _DRIVER_SUFFIX


def pages_driver_path(cache_path: str) -> str:
    """The driver record to read and write: an existing full-name file stays in use."""
    short = short_driver_path(cache_path)
    full = cache_path[:-len(_CACHE_SUFFIX)] + _DRIVER_SUFFIX
    return full if not os.path.exists(short) and os.path.exists(full) else short


def book_sidecar_path(book_dir: str, kind: str) -> str:
    """`<book_dir>/<kind>.json`, or the older `<book_dir>/<Book>_<kind>.json` when only that exists.

    `kind` is "metadata" or "image_descriptions"."""
    short = os.path.join(book_dir, f"{kind}.json")
    full = os.path.join(book_dir, f"{os.path.basename(os.path.normpath(book_dir))}_{kind}.json")
    return full if not os.path.exists(short) and os.path.exists(full) else short
