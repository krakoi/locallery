"""All SQLite, ranking, and inference work belongs to one worker thread."""

import traceback
from threading import Event

from . import duplicates, storage
from .cancellation import ScanCancelled
from .db import (
    IMAGE_SELECT,
    folder_scope,
    folders,
    open_database,
    to_image,
    vector_from,
)
from .embedding import Embedder
from .groups import generate_groups
from .indexer import initial_progress, scan
from .vectors import Vectors


class Service:
    def __init__(self, config, report, embedder_factory=Embedder):
        self.config, self.report = config, report
        self.embedder = embedder_factory(config)
        self.db = None
        self.vectors = None
        self.progress = initial_progress()
        self.stopping = Event()

    def stop(self):
        self.stopping.set()

    def check_running(self):
        if self.stopping.is_set():
            raise ScanCancelled("Shutdown requested")

    def publish(self, **updates):
        self.check_running()
        self.progress = self.progress | updates
        self.report(self.progress | {"errors": list(self.progress["errors"])})

    def rescan(self, gallery_id=None, confirm_empty=False):
        """Scan one gallery, or all of them when none is given.

        Until a full scan has succeeded, other galleries may lack a vector index or
        hold half-updated records, so one gallery alone cannot make the library ready.
        """
        scan_all = gallery_id is None or self.progress["stage"] != "ready"
        self.progress = initial_progress()
        try:
            chosen = [
                gallery
                for gallery in self.config.galleries
                if scan_all or gallery.id == gallery_id
            ]
            self.publish(message="Loading EmbeddingGemma 2")
            if self.db is None:
                self.db = open_database(self.config)
                self.vectors = Vectors(self.db)
            self.embedder.load()
            self.check_running()

            failed, errors = 0, []
            for gallery in chosen:
                # The user confirmed only the gallery they named.
                confirmed = confirm_empty and gallery.id == gallery_id
                self.scan_gallery(gallery, confirmed, failed, errors)
                failed, errors = self.progress["failed"], self.progress["errors"]
            self.publish(
                busy=False,
                stage="ready",
                etaSeconds=None,
                message=f"Ready · {self.progress['failed']} errors; see scan details"
                if self.progress["failed"]
                else "Library ready",
            )
        except ScanCancelled:
            self.progress = self.progress | dict(
                busy=False, stage="stopped", message="Indexing stopped", etaSeconds=None
            )
            self.report(self.progress)
        except Exception as exception:
            if self.stopping.is_set():
                return
            traceback.print_exc()
            self.publish(busy=False, stage="error", message=str(exception))

    def scan_gallery(self, gallery, confirm_empty, failed, errors):
        """Scan and rank one gallery, adding to errors of those already scanned."""
        prefix = f"{gallery.name} · " if len(self.config.galleries) > 1 else ""

        def update(progress):
            own = [
                error | {"path": prefix + error["path"]} for error in progress["errors"]
            ]
            self.progress = progress | dict(
                message=prefix + progress["message"],
                failed=failed + progress["failed"],
                errors=(errors + own)[:30],
            )
            self.publish()

        scan(
            self.config,
            gallery,
            self.db,
            self.embedder,
            update,
            self.check_running,
            confirm_empty,
        )
        self.publish(stage="ranking", message=f"{prefix}Building vector index")
        self.vectors.rebuild(
            gallery.id,
            lambda count: self.publish(
                message=f"{prefix}Building vector index · {count:,} images"
            ),
        )
        self.publish(stage="grouping", message=f"{prefix}Training discovery groups")
        generate_groups(
            self.db,
            gallery.id,
            lambda done, total: self.publish(
                message=f"{prefix}Grouping images · {done:,} / {total:,}"
            ),
            self.check_running,
        )

    def close(self):
        if self.db is not None:
            self.db.close()

    def require_ready(self):
        self.check_running()
        if self.progress["stage"] != "ready":
            raise ValueError("Library is not ready; resolve the scan error and rescan")

    def roots(self):
        """Paths of the galleries that are open and available."""
        ready = {
            row["id"]
            for row in self.db.execute("SELECT id FROM galleries WHERE status='ready'")
        }
        return {
            gallery.id: gallery.path
            for gallery in self.config.galleries
            if gallery.id in ready
        }

    def require_gallery(self, gallery_id):
        self.require_ready()
        if gallery_id in self.roots():
            return
        if any(gallery.id == gallery_id for gallery in self.config.galleries):
            raise ValueError("Gallery is unavailable; reconnect its folder and rescan")
        raise ValueError("Gallery not found")

    def get_galleries(self):
        self.require_ready()
        rows = {
            row["id"]: row
            for row in self.db.execute(
                "SELECT g.id,g.status,count(i.key) AS count FROM galleries g LEFT JOIN images i ON i.gallery_id=g.id AND i.status='ready' GROUP BY g.id"
            )
        }
        return [
            dict(
                id=gallery.id,
                name=gallery.name,
                path=str(gallery.path),
                status=rows[gallery.id]["status"],
                count=rows[gallery.id]["count"],
            )
            for gallery in self.config.galleries
        ]

    def get_image(self, image_id):
        self.require_ready()
        row = self.db.execute(IMAGE_SELECT + " AND i.id=?", (image_id,)).fetchone()
        if not row or row["galleryId"] not in self.roots():
            raise ValueError("Image not found")
        return to_image(row)

    def get_folders(self, gallery_id):
        self.require_gallery(gallery_id)
        return folders(self.db, gallery_id)

    def get_images(self, gallery_id, page, page_size, folder_id=None, group_id=None):
        self.require_gallery(gallery_id)
        condition, args = " AND i.gallery_id=?", [gallery_id]
        if folder_id:
            if not self.db.execute(
                "SELECT id FROM folders WHERE id=? AND gallery_id=?",
                (folder_id, gallery_id),
            ).fetchone():
                raise ValueError("Folder not found")
            condition += " AND i.folder_id=?"
            args.append(folder_id)
        if group_id is not None:
            condition += " AND i.group_id=?"
            args.append(group_id)
        total = self.db.execute(
            "SELECT COUNT(*) FROM images i WHERE i.status='ready'" + condition, args
        ).fetchone()[0]
        rows = self.db.execute(
            IMAGE_SELECT
            + condition
            + " ORDER BY i.path COLLATE NOCASE LIMIT ? OFFSET ?",
            (*args, page_size, (page - 1) * page_size),
        )
        return dict(
            items=[to_image(row) for row in rows],
            total=total,
            page=page,
            pageSize=page_size,
        )

    def get_groups(self, gallery_id):
        import json

        self.require_gallery(gallery_id)
        groups = []
        for row in self.db.execute(
            "SELECT * FROM groups WHERE gallery_id=? ORDER BY count DESC,id",
            (gallery_id,),
        ):
            representatives = []
            for key in json.loads(row["representatives"]):
                image = self.db.execute(
                    IMAGE_SELECT + " AND i.key=?", (key,)
                ).fetchone()
                if image:
                    representatives.append(to_image(image))
            groups.append(
                dict(id=row["id"], count=row["count"], representatives=representatives)
            )
        return groups

    def image_file(self, image_id, kind):
        self.require_ready()
        image = self.get_image(image_id)
        if kind == "preview":
            from pathlib import Path

            row = self.db.execute(
                "SELECT a.cache FROM images i JOIN assets a ON a.id=i.asset_id WHERE i.id=?",
                (image_id,),
            ).fetchone()
            file = Path(row["cache"]).resolve()
            if not file.is_relative_to(self.config.storage):
                raise ValueError("Preview is outside application storage")
        else:
            root = self.roots()[image["galleryId"]]
            file = (root / image["path"]).resolve()
            if not file.is_relative_to(root):
                raise ValueError("File is outside the image library")
        if not file.is_file():
            raise ValueError("File not found; rescan the library")
        return file

    def search(self, request):
        self.require_ready()
        # A gallery's ID is also its root folder's, so either one sets the scope.
        folder = request.get("folderId") or request.get("galleryId")
        if not folder:
            raise ValueError("Choose a gallery to search")
        self.require_gallery(folder_scope(self.db, folder)[0])
        query = (request.get("query") or "").strip()
        reference = None
        if image_id := request.get("referenceImageId"):
            reference = self.db.execute(
                "SELECT i.key,a.vector,a.cache,a.media_type,a.video_manifest FROM images i JOIN assets a ON a.id=i.asset_id WHERE i.status='ready' AND i.id=?",
                (image_id,),
            ).fetchone()
            if not reference:
                raise ValueError("Reference image not found")
        if query:
            if reference and reference["media_type"] == "video":
                vector = self.embedder.embed(
                    query=query, video=reference["video_manifest"]
                )
            else:
                vector = self.embedder.embed(
                    query=query, image=reference["cache"] if reference else None
                )
        elif reference:
            vector = vector_from(reference["vector"])
        else:
            raise ValueError("Enter a search or select a reference image")
        self.check_running()
        matches = self.vectors.search(
            vector, folder, reference["key"] if reference else None
        )
        return dict(
            items=[
                to_image(
                    self.db.execute(IMAGE_SELECT + " AND i.key=?", (key,)).fetchone()
                )
                | {"score": score}
                for key, score in matches
            ],
            total=len(matches),
        )

    def find_duplicates(self, request):
        self.require_ready()
        return duplicates.compare(
            self.db,
            self.roots(),
            request.get("leftFolderId"),
            request.get("rightFolderId"),
            request.get("threshold"),
            self.config.preparation_workers,
            self.check_running,
        )

    def trash(self, items):
        self.require_ready()
        return duplicates.trash(
            self.db, self.vectors, self.roots(), items, self.check_running
        )

    def open_ids(self):
        return {gallery.id for gallery in self.config.galleries}

    def index_summary(self):
        self.require_ready()
        return storage.summary(self.db, self.config.storage, self.open_ids())

    def clean_up(self, gallery_ids):
        self.require_ready()
        storage.clean_up(self.db, self.config.storage, gallery_ids, self.open_ids())
        return self.index_summary()
