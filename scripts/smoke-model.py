"""Explicit real-model check on a small read-only library.

Run: .venv/bin/python scripts/smoke-model.py /path/to/photos
"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from locallery.config import Config, Gallery
from locallery.service import Service

source = Path(sys.argv[1]).resolve()
storage = TemporaryDirectory(prefix="locallery-smoke-")
gallery = Gallery(source, source.name)
service = Service(
    Config((gallery,), Path(storage.name)),
    lambda progress: (
        print(progress["stage"], progress["message"], flush=True)
        if not progress["busy"]
        else None
    ),
)
try:
    service.rescan()
    if service.progress["stage"] != "ready":
        raise RuntimeError(service.progress["message"])
    if service.progress["failed"]:
        raise RuntimeError(str(service.progress["errors"]))
    print("First scan:", service.progress)
    for query in ("a cat", "a bowl of soup"):
        result = service.search({"galleryId": gallery.id, "query": query})
        print(
            query,
            [(item["path"], round(item["score"], 3)) for item in result["items"][:3]],
        )
    items = service.get_images(gallery.id, 1, 1)["items"]
    if items:
        reference = items[0]["id"]
        refined = service.search(
            {
                "galleryId": gallery.id,
                "referenceImageId": reference,
                "query": "a cat",
            }
        )
        assert all(item["id"] != reference for item in refined["items"])
        print("Refinement returned", refined["total"], "results")
    service.rescan()
    assert service.progress["stage"] == "ready" and service.progress["indexed"] == 0
    print("Unchanged scan reused", service.progress["unchanged"], "images")
finally:
    service.close()
    storage.cleanup()
