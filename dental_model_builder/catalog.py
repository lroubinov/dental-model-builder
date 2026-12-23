"""Local model metadata and verified STL archives."""

from contextlib import closing
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from shutil import copyfile
import sqlite3
from tempfile import NamedTemporaryFile


# Rows for files that were loaded but are not a finished model yet.
SCAN = "Scan"
OPEN_DRAFT = "Draft"
UNFINISHED = (SCAN, OPEN_DRAFT)


def data_root():
    override = os.environ.get("DENTAL_MODEL_DATA")
    if override:
        return Path(override).resolve()
    local = os.environ.get("LOCALAPPDATA")
    return Path(local) / "DentalModelBuilder" if local else legacy_data_root()


def legacy_data_root():
    return Path(__file__).resolve().parents[1] / "Dental Library"


def copy_legacy_catalog(destination, *, legacy=None):
    """Copy an earlier workspace catalog once, preserving its row IDs."""
    legacy = legacy_data_root() if legacy is None else Path(legacy)
    destination = Path(destination)
    if legacy.resolve() == destination.resolve() or not legacy.is_dir():
        return False
    migrated_watch = False
    for filename in ("catalog.sqlite3", "watch.sqlite3"):
        source = legacy / filename
        target = destination / filename
        if not source.is_file() or target.exists():
            continue
        destination.mkdir(parents=True, exist_ok=True)
        if filename == "catalog.sqlite3":
            backups = destination / "archives"
            backups.mkdir(exist_ok=True)
            for archive in (legacy / "archives").glob("*.dmb"):
                if not (backups / archive.name).exists():
                    with NamedTemporaryFile(dir=backups, delete=False) as temporary:
                        path = Path(temporary.name)
                    try:
                        copyfile(archive, path)
                        path.replace(backups / archive.name)
                    finally:
                        path.unlink(missing_ok=True)
        with NamedTemporaryFile(dir=destination, delete=False) as temporary:
            path = Path(temporary.name)
        try:
            with closing(sqlite3.connect(source)) as original, closing(sqlite3.connect(path)) as copied:
                original.backup(copied)
            path.replace(target)
        finally:
            path.unlink(missing_ok=True)
        migrated_watch |= filename == "watch.sqlite3"
    return migrated_watch


def filter_models(models, query, jaw=None, clinic=None):
    terms = query.casefold().split()
    visible = []
    for row in models:
        if jaw is not None and row["jaw"] != jaw:
            continue
        if clinic is not None and (row.get("clinic") or "").casefold() != clinic.casefold():
            continue
        fields = [row.get(key) or "" for key in ("patient", "clinic", "scan_date", "processed_at", "filename", "model_type", "jaw")]
        fields.append({"upper": "עליונה עליון", "lower": "תחתונה תחתון"}.get(row["jaw"], ""))
        searchable = " ".join(fields).casefold()
        if all(term in searchable for term in terms):
            visible.append(row)
    return visible


def scan_details(source, watch_root=None):
    source = Path(source)
    clinic = None
    if watch_root is not None:
        relative = source.resolve().relative_to(Path(watch_root).resolve())
        if len(relative.parts) > 1:
            clinic = relative.parts[0]
    name = source.stem
    jaw_match = re.search(r"(?:[ _-]*(upper|lower)[ _-]*jaw|[ _-]+(upper|lower))$", name, re.IGNORECASE)
    jaw = (jaw_match[1] or jaw_match[2]).lower() if jaw_match else None
    if jaw_match:
        name = name[:jaw_match.start()]
    date = None
    match = re.search(r"(?<!\d)(20\d{12}|20\d{6}|20\d{2}-\d{2}-\d{2})(?!\d)", name)
    if match:
        formats = {14: "%Y%m%d%H%M%S", 8: "%Y%m%d", 10: "%Y-%m-%d"}
        try:
            date = datetime.strptime(match[0], formats[len(match[0])]).date().isoformat()
        except ValueError:
            pass
        else:
            name = name[:match.start()] + " " + name[match.end():]
    return " ".join(name.replace("_", " ").split()).strip(" -"), date, jaw, clinic


def local_scan_date():
    return datetime.now().astimezone().date().isoformat()


def file_arrival_date(source):
    """Use the filesystem creation date when the watcher did not see the file arrive."""
    try:
        stat = Path(source).stat()
    except OSError:
        return local_scan_date()
    created = getattr(stat, "st_birthtime", None)
    if created is None and os.name == "nt":
        created = stat.st_ctime
    return datetime.fromtimestamp(created).date().isoformat() if created is not None else local_scan_date()


def validate_final_stl(source, model_type=None):
    import trimesh

    return validate_final_mesh(trimesh.load_mesh(source, file_type="stl"), model_type)


def validate_final_mesh(mesh, model_type=None):
    if not mesh.is_volume or mesh.body_count != 1:
        import numpy as np

        counts = np.bincount(mesh.edges_unique_inverse)
        raise ValueError(
            "The saved STL is not one closed volume. "
            f"After reopening: {mesh.body_count} connected components, "
            f"{np.count_nonzero(counts == 1)} open edges, "
            f"{np.count_nonzero(counts > 2)} edges shared by more than two triangles. "
            f"Consistent triangle orientation: {'yes' if mesh.is_winding_consistent else 'no'}."
        )
    if model_type == "Hollow":
        from experiments.approved_base_hollow import verify_exported_opening

        verify_exported_opening(mesh)
    return mesh


def repair_isolated_stl_edge(source, model_type=None):
    """Rebuild the four faces around one short edge in a single closed shell."""
    from io import BytesIO

    import numpy as np
    import trimesh
    from .printable_edit import delete_and_fill_scan

    mesh = trimesh.load_mesh(BytesIO(source), file_type="stl")
    counts = np.bincount(mesh.edges_unique_inverse)
    bad = np.flatnonzero(counts != 2)
    if len(bad) != 1 or counts[bad[0]] != 4 or mesh.body_count != 1 or not mesh.is_winding_consistent:
        return None
    a, b = mesh.vertices[mesh.edges_unique[bad[0]]]
    if np.linalg.norm(a - b) > .2 or min(a[2], b[2]) <= mesh.bounds[0, 2] + .05:
        return None
    selected = np.flatnonzero((mesh.edges_unique_inverse.reshape(-1, 3) == bad[0]).any(axis=1))
    repaired = delete_and_fill_scan(mesh, selected)
    data = repaired.export(file_type="stl")
    reopened = validate_final_stl(BytesIO(data), model_type)
    if np.allclose(mesh.bounds, reopened.bounds, rtol=0, atol=1e-5):
        return data, reopened
    return None


class Catalog:
    def __init__(self, root=None):
        self.root = Path(root) if root is not None else data_root()

    def _connect(self):
        self.root.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.root / "catalog.sqlite3", timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY, source TEXT NOT NULL, patient TEXT NOT NULL, scan_date TEXT,
            jaw TEXT, clinic TEXT, processed_at TEXT NOT NULL, model_type TEXT, filename TEXT NOT NULL,
            digest TEXT NOT NULL, raw_size INTEGER NOT NULL, packed_size INTEGER NOT NULL,
            UNIQUE(source, digest)
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS model_engraving (
            model_id INTEGER PRIMARY KEY, geometry TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS jaw_pairs (
            upper_id INTEGER NOT NULL, lower_id INTEGER NOT NULL, PRIMARY KEY (upper_id, lower_id)
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS jaw_pair_poses (
            upper_id INTEGER NOT NULL, lower_id INTEGER NOT NULL, matrix TEXT NOT NULL,
            PRIMARY KEY (upper_id, lower_id)
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS jaw_pair_workspaces (
            upper_id INTEGER NOT NULL, lower_id INTEGER NOT NULL, settings TEXT NOT NULL,
            connector BLOB, connector_base BLOB, PRIMARY KEY (upper_id, lower_id)
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS loaded_files (
            source TEXT PRIMARY KEY, digest TEXT NOT NULL
        )""")
        return db

    def _file_details(self, source, watch_root=None, arrival_date=None):
        if watch_root is None:
            from .folder_watch import WatchQueue

            config = WatchQueue(self.root).configuration()
            if config and Path(source).is_relative_to(config[0]):
                watch_root = config[0]
        patient, _, jaw, clinic = scan_details(source, watch_root)
        date = arrival_date
        if date is None and watch_root is not None:
            from .folder_watch import WatchQueue

            date = WatchQueue(self.root).arrival_date(watch_root, source)
        return patient, date or file_arrival_date(source), jaw, clinic

    def register_file(self, path, model_type=SCAN, watch_root=None):
        """List a file as soon as it is loaded. The backup is packed later by pack_pending."""
        raw = Path(path).read_bytes()
        digest = sha256(raw).hexdigest()
        source = str(Path(path).resolve())
        patient, date, jaw, clinic = self._file_details(source, watch_root)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            loaded = db.execute("SELECT digest FROM loaded_files WHERE source=?", (source,)).fetchone()
            db.execute("INSERT OR REPLACE INTO loaded_files VALUES (?, ?)", (source, digest))
            rows = db.execute("SELECT id, digest, model_type FROM models WHERE source=?", (source,)).fetchall()
            row = next((row for row in rows if row["digest"] == digest), None)
            if row is not None:
                if row["model_type"] != SCAN or model_type == SCAN:
                    return row["id"]
                # The scan turned out to be a closed model and was opened as one.
                model_id = row["id"]
                db.execute("UPDATE models SET model_type=? WHERE id=?", (model_type, model_id))
            elif rows and (loaded is None or loaded["digest"] == digest):
                return rows[-1]["id"]  # A model of this same file is already listed.
            elif model_type != SCAN and (copy := db.execute("SELECT id FROM models WHERE digest=?", (digest,)).fetchone()):
                return copy["id"]  # An exported copy of a model that is already listed.
            else:
                model_id = db.execute("""INSERT INTO models
                    (source, patient, scan_date, jaw, clinic, processed_at, model_type, filename, digest, raw_size, packed_size)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)""",
                    (source, patient, date, jaw, clinic, datetime.now().astimezone().isoformat(timespec="seconds"),
                     model_type, Path(path).name, digest, len(raw))).lastrowid
            if model_type not in UNFINISHED and jaw and patient.strip():
                identity = tuple(" ".join((value or "").casefold().split()) for value in (patient, clinic))
                self._pair_unlinked_models(db, identity=identity)
            return model_id

    def pack_pending(self, stopped=lambda: False):
        """Back up the listed files that have no archive yet. Returns the errors, one per file."""
        from .stl_archive import pack_stl, unpack_stl

        errors = []
        folder = self.root / "archives"
        for model in [model for model in self.models() if not model["packed_size"]]:
            if stopped():
                break
            try:
                raw = self.read_stl(model)
                packed = pack_stl(raw)
                if unpack_stl(packed) != raw:
                    raise ValueError("The archived STL could not be restored exactly.")
                folder.mkdir(parents=True, exist_ok=True)
                with closing(self._connect()) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    if not db.execute("SELECT 1 FROM models WHERE digest=? AND packed_size=0",
                                      (model["digest"],)).fetchone():
                        continue  # Deleted, or replaced by the finished model, while it was packed.
                    with NamedTemporaryFile(dir=folder, delete=False) as temporary:
                        path = Path(temporary.name)
                        temporary.write(packed)
                    try:
                        path.replace(folder / f"{model['digest']}.dmb")
                    finally:
                        path.unlink(missing_ok=True)
                    db.execute("UPDATE models SET packed_size=? WHERE digest=? AND packed_size=0",
                               (len(packed), model["digest"]))
            except (OSError, ValueError) as error:
                errors.append(f"{model['filename']}: {error}")
        return errors

    def save_jaw_pair(self, upper_id, lower_id, matrix=None, *, workspace=None):
        with closing(self._connect()) as db, db:
            jaws = dict(db.execute("SELECT id, jaw FROM models WHERE id IN (?, ?)", (upper_id, lower_id)))
            if db.execute("SELECT 1 FROM models WHERE id IN (?, ?) AND model_type IN (?, ?)",
                          (upper_id, lower_id, *UNFINISHED)).fetchone():
                raise ValueError("Build both models before linking them.")
            if jaws.get(upper_id) != "upper" or jaws.get(lower_id) != "lower":
                raise ValueError("Select one upper and one lower model.")
            db.execute("INSERT OR IGNORE INTO jaw_pairs VALUES (?, ?)", (upper_id, lower_id))
            if matrix is not None:
                db.execute("""INSERT INTO jaw_pair_poses VALUES (?, ?, ?)
                    ON CONFLICT(upper_id, lower_id) DO UPDATE SET matrix=excluded.matrix""",
                           (upper_id, lower_id, json.dumps(matrix)))

            if workspace is not None:
                settings, connector, connector_base = workspace
                db.execute("""INSERT OR REPLACE INTO jaw_pair_workspaces VALUES (?, ?, ?, ?, ?)""",
                           (upper_id, lower_id, json.dumps(settings), connector, connector_base))

    def jaw_pair_workspace(self, upper_id, lower_id):
        with closing(self._connect()) as db:
            row = db.execute("""SELECT settings, connector, connector_base FROM jaw_pair_workspaces
                WHERE upper_id=? AND lower_id=?""", (upper_id, lower_id)).fetchone()
        return (json.loads(row[0]), row[1], row[2]) if row else None

    def jaw_pair_pose(self, upper_id, lower_id):
        with closing(self._connect()) as db:
            row = db.execute("SELECT matrix FROM jaw_pair_poses WHERE upper_id=? AND lower_id=?",
                             (upper_id, lower_id)).fetchone()
        return json.loads(row[0]) if row else None

    def pair_batch_models(self, items):
        ids = {item.catalog_id for item in items if item.catalog_id}
        if not ids:
            return
        groups = {}
        for row in self.models():
            if row["id"] in ids and row["patient"].strip() and row["jaw"] in {"upper", "lower"}:
                key = tuple((row[field] or "").strip().casefold() for field in ("patient", "clinic"))
                groups.setdefault(key, {}).setdefault(row["jaw"], []).append(row["id"])
        for jaws in groups.values():
            upper, lower = jaws.get("upper", []), jaws.get("lower", [])
            if len(upper) == len(lower) == 1:
                self.save_jaw_pair(upper[0], lower[0])

    @staticmethod
    def _pair_unlinked_models(db, *, identity=None):
        rows = db.execute("""SELECT m.id, m.source, m.patient, m.clinic, m.jaw,
                    EXISTS(SELECT 1 FROM jaw_pairs p JOIN models u ON u.id=p.upper_id
                           JOIN models l ON l.id=p.lower_id
                           WHERE m.source IN (u.source, l.source)) AS linked
                FROM models m WHERE m.jaw IN ('upper', 'lower')
                    AND COALESCE(m.model_type, '') NOT IN (?, ?) ORDER BY m.id DESC""", UNFINISHED)
        groups = {}
        for row in rows:
            key = tuple(" ".join((row[field] or "").casefold().split()) for field in ("patient", "clinic"))
            if row["linked"] or not key[0] or (identity is not None and key != identity):
                continue
            groups.setdefault(key, {}).setdefault(row["jaw"], {}).setdefault(row["source"], row["id"])
        for jaws in groups.values():
            upper, lower = jaws.get("upper", {}), jaws.get("lower", {})
            if len(upper) == len(lower) == 1 and upper.keys() != lower.keys():
                db.execute("INSERT OR IGNORE INTO jaw_pairs VALUES (?, ?)",
                           (next(iter(upper.values())), next(iter(lower.values()))))

    def pair_unlinked_models(self):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._pair_unlinked_models(db)

    def jaw_pairs(self):
        with closing(self._connect()) as db:
            return [tuple(row) for row in db.execute("""SELECT upper_id, lower_id FROM jaw_pairs
                JOIN models u ON u.id = upper_id AND u.jaw = 'upper'
                JOIN models l ON l.id = lower_id AND l.jaw = 'lower'
                ORDER BY jaw_pairs.rowid DESC""")]

    def archive(self, item, stl, watch_root=None, *, verified=False, jaw_override=None):
        from io import BytesIO
        import lzma

        from .stl_archive import pack_stl, unpack_stl

        raw = Path(stl).read_bytes()
        if not verified:
            validate_final_stl(BytesIO(raw), item.model_type)
        digest = sha256(raw).hexdigest()
        folder = self.root / "archives"
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / f"{digest}.dmb"
        try:
            intact = destination.exists() and sha256(unpack_stl(destination.read_bytes())).hexdigest() == digest
        except (FileNotFoundError, ValueError, lzma.LZMAError, IndexError):
            intact = False
        packed = None if intact else pack_stl(raw)
        if packed is not None and unpack_stl(packed) != raw:
            raise ValueError("The archived STL could not be restored exactly.")
        source = str(Path(item.source).resolve())
        patient, date, jaw, clinic = self._file_details(source, watch_root, item.arrival_date)
        jaw = jaw_override or jaw
        try:
            loaded_digest = sha256(Path(source).read_bytes()).hexdigest()
        except OSError:
            loaded_digest = None  # The listed scan may be the only copy left, so it stays.
        replaced = None
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not intact or not destination.exists():
                if packed is None:
                    packed = pack_stl(raw)
                    if unpack_stl(packed) != raw:
                        raise ValueError("The archived STL could not be restored exactly.")
                with NamedTemporaryFile(dir=folder, delete=False) as temporary:
                    temporary_path = Path(temporary.name)
                    temporary.write(packed)
                try:
                    temporary_path.replace(destination)
                finally:
                    temporary_path.unlink(missing_ok=True)
            size = destination.stat().st_size
            loaded = db.execute("""SELECT * FROM models WHERE source=? AND digest=? AND NOT EXISTS
                (SELECT 1 FROM jaw_pair_poses WHERE models.id IN (upper_id, lower_id))""",
                (source, loaded_digest)).fetchone()
            if loaded is not None:
                # The finished model takes over the row of the file it was made from, with any edited details.
                patient, clinic = loaded["patient"], loaded["clinic"]
                jaw = jaw_override or loaded["jaw"]
                if digest == loaded_digest:
                    db.execute("UPDATE models SET model_type=?, packed_size=? WHERE id=?",
                               (item.model_type or loaded["model_type"], size, loaded["id"]))
                elif db.execute("SELECT 1 FROM models WHERE source=? AND digest=?", (source, digest)).fetchone():
                    db.execute("DELETE FROM models WHERE id=?", (loaded["id"],))
                    db.execute("DELETE FROM jaw_pairs WHERE ? IN (upper_id, lower_id)", (loaded["id"],))
                    replaced = loaded_digest
                else:
                    db.execute("""UPDATE models SET processed_at=?, model_type=?, filename=?, digest=?, raw_size=?,
                        packed_size=? WHERE id=?""",
                        (datetime.now().astimezone().isoformat(timespec="seconds"), item.model_type, Path(stl).name,
                         digest, len(raw), size, loaded["id"]))
                    replaced = loaded_digest
            db.execute("""INSERT OR IGNORE INTO models
                (source, patient, scan_date, jaw, clinic, processed_at, model_type, filename, digest, raw_size, packed_size)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (source, patient, date, jaw, clinic, datetime.now().astimezone().isoformat(timespec="seconds"),
                 item.model_type, Path(stl).name, digest, len(raw), size))
            model_id = db.execute("SELECT id FROM models WHERE source=? AND digest=?", (source, digest)).fetchone()[0]
            if jaw_override:
                db.execute("UPDATE models SET jaw=? WHERE id=?", (jaw_override, model_id))
            if geometry := getattr(item, "engraving_geometry", None):
                db.execute("""INSERT INTO model_engraving (model_id, geometry) VALUES (?, ?)
                    ON CONFLICT(model_id) DO UPDATE SET geometry=excluded.geometry""",
                    (model_id, json.dumps(geometry)))
            if jaw and patient.strip():
                identity = tuple(" ".join((value or "").casefold().split()) for value in (patient, clinic))
                self._pair_unlinked_models(db, identity=identity)
        if replaced is not None:
            self._delete_unused_archive(replaced)
        return model_id

    def _delete_unused_archive(self, digest):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM models WHERE digest=? LIMIT 1", (digest,)).fetchone():
                try:
                    (self.root / "archives" / f"{digest}.dmb").unlink(missing_ok=True)
                except OSError:
                    pass  # An unused backup only takes space.

    def update_pair_workspace(self, upper_id, lower_id, matrix, workspace, changes):
        """Replace the saved geometry of existing jaws while keeping their catalog IDs."""
        from io import BytesIO
        from .stl_archive import pack_stl, unpack_stl

        prepared = []
        for model_id, raw, model_type, geometry in changes:
            validate_final_stl(BytesIO(raw), model_type)
            packed = pack_stl(raw)
            if unpack_stl(packed) != raw:
                raise ValueError("The edited STL backup could not be restored exactly.")
            prepared.append((model_id, sha256(raw).hexdigest(), raw, packed, model_type, geometry))
        folder = self.root / "archives"
        folder.mkdir(parents=True, exist_ok=True)
        old_digests = set()
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            roles = dict(db.execute("SELECT id, jaw FROM models WHERE id IN (?, ?)", (upper_id, lower_id)))
            if roles != {upper_id: "upper", lower_id: "lower"}:
                raise ValueError("The original catalog pair is no longer available.")
            for model_id, digest, raw, packed, model_type, geometry in prepared:
                row = db.execute("SELECT source, digest FROM models WHERE id=?", (model_id,)).fetchone()
                if model_id not in roles or row is None:
                    raise ValueError("The original jaw is no longer available.")
                if db.execute("SELECT 1 FROM models WHERE source=? AND digest=? AND id<>?",
                              (row["source"], digest, model_id)).fetchone():
                    raise ValueError("An identical backup already exists for this scan in another catalog entry.")
                old_digests.add(row["digest"])
                destination = folder / f"{digest}.dmb"
                if not destination.exists():
                    with NamedTemporaryFile(dir=folder, delete=False) as temporary:
                        temporary_path = Path(temporary.name)
                        temporary.write(packed)
                    try:
                        temporary_path.replace(destination)
                    finally:
                        temporary_path.unlink(missing_ok=True)
                db.execute("""UPDATE models SET digest=?, raw_size=?, packed_size=?, model_type=?
                              WHERE id=?""", (digest, len(raw), destination.stat().st_size, model_type, model_id))
                db.execute("""INSERT OR REPLACE INTO model_engraving VALUES (?, ?)""",
                           (model_id, json.dumps(geometry)))
            db.execute("INSERT OR IGNORE INTO jaw_pairs VALUES (?, ?)", (upper_id, lower_id))
            db.execute("INSERT OR REPLACE INTO jaw_pair_poses VALUES (?, ?, ?)", (upper_id, lower_id, json.dumps(matrix)))
            settings, connector, connector_base = workspace
            db.execute("INSERT OR REPLACE INTO jaw_pair_workspaces VALUES (?, ?, ?, ?, ?)",
                       (upper_id, lower_id, json.dumps(settings), connector, connector_base))
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for digest in old_digests:
                if not db.execute("SELECT 1 FROM models WHERE digest=? LIMIT 1", (digest,)).fetchone():
                    try:
                        (folder / f"{digest}.dmb").unlink(missing_ok=True)
                    except OSError:
                        pass

    def delete(self, model):
        digest = model["digest"]
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("Invalid backup identifier.")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            deleted = db.execute("DELETE FROM models WHERE id=? AND source=? AND digest=?",
                                 (model["id"], model["source"], digest)).rowcount
            if not deleted:
                return
            db.execute("DELETE FROM model_engraving WHERE model_id=?", (model["id"],))
            db.execute("DELETE FROM jaw_pairs WHERE upper_id=? OR lower_id=?", (model["id"], model["id"]))
            db.execute("DELETE FROM jaw_pair_poses WHERE upper_id=? OR lower_id=?", (model["id"], model["id"]))
            db.execute("DELETE FROM jaw_pair_workspaces WHERE upper_id=? OR lower_id=?", (model["id"], model["id"]))
            db.commit()
            # A concurrent archive may have registered the same STL since commit.
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM models WHERE digest=? LIMIT 1", (digest,)).fetchone():
                (self.root / "archives" / f"{digest}.dmb").unlink(missing_ok=True)

    def models(self):
        with closing(self._connect()) as db:
            return [dict(row) for row in db.execute("""SELECT models.*, model_engraving.geometry AS engraving_geometry
                FROM models LEFT JOIN model_engraving ON models.id = model_engraving.model_id ORDER BY models.id DESC""")]

    def update(self, model_id, patient, scan_date, jaw, clinic):
        if scan_date:
            scan_date = datetime.strptime(scan_date, "%Y-%m-%d").date().isoformat()
        if jaw not in {None, "upper", "lower"}:
            raise ValueError("Choose Upper or Lower jaw.")
        with closing(self._connect()) as db, db:
            db.execute("UPDATE models SET patient=?, scan_date=?, jaw=?, clinic=? WHERE id=?",
                       (patient.strip(), scan_date, jaw, clinic.strip() or None, model_id))

    def read_stl(self, model):
        from .stl_archive import unpack_stl

        archive = self.root / "archives" / f"{model['digest']}.dmb"
        if not archive.exists() and not model["packed_size"]:
            raw = Path(model["source"]).read_bytes()  # Just loaded, the backup is not written yet.
        else:
            raw = unpack_stl(archive.read_bytes())
        if sha256(raw).hexdigest() != model["digest"]:
            raise ValueError("The backup failed its integrity check.")
        return raw

    def restore(self, model, path):
        raw = self.read_stl(model)
        with Path(path).open("xb") as output:
            output.write(raw)
