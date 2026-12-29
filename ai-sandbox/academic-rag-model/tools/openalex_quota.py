"""Shows today's OpenAlex budget for the key in ai-sandbox/.env. Asking costs nothing.

    python -m tools.openalex_quota
"""
from __future__ import annotations

from core.env.gemini_utils import load_dotenv_override
from core.env.openalex import describe_quota, low_budget_warning, openalex_key, openalex_quota


def main() -> int:
    load_dotenv_override()  # also brings in OPENALEX_WARN_BELOW_USD
    quota = openalex_quota()
    if quota is None:
        print("Could not read the OpenAlex budget (offline, or the key was refused).")
        return 1
    print(describe_quota(quota))
    if not openalex_key():
        print("No OPENALEX_API_KEY is set: this is the small budget shared by everyone on your network.")
    warning = low_budget_warning(quota)
    if warning:
        print(warning)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
