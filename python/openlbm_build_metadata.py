"""Choose runtime requirements at build time, before pip resolves the wheel."""

import os
from collections.abc import Mapping
from typing import Any


def dynamic_metadata(settings: Mapping[str, Any], project: Mapping[str, Any]) -> dict[str, Any]:
    profile = settings["manylinux2014" if os.getenv("OPENLBM_MANYLINUX2014") == "1" else "default"]
    return {
        "requires-python": profile["python"],
        "dependencies": list(profile["dependencies"]),
        "optional-dependencies": {
            # Keep the xarray extra for existing install commands.
            "xarray": ["xarray>=2023.1"],
            "aim": [profile["aim"]],
            "dev": [*settings["dev"], profile["aim"]],
        },
    }


def dynamic_wheel(settings: Mapping[str, Any]) -> dict[str, bool]:
    """Mark the varying fields in the sdist's PKG-INFO (PEP 643)."""
    # Both ordinary and extra requirements use Requires-Dist. Extra names stay fixed.
    return {"requires-python": True, "dependencies": True}
