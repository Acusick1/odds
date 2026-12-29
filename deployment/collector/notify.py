"""Send one critical Discord alert from the collector, without needing its database."""

from __future__ import annotations

import asyncio
import sys

from odds_core.alerts import send_critical
from odds_core.config import get_settings


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <message>")
    if not get_settings().alerts_deliverable:
        raise SystemExit("alerts are off")
    asyncio.run(send_critical(f"🚨 {sys.argv[1]}"))


if __name__ == "__main__":
    main()
