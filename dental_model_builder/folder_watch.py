"""Persistent Windows watch queue, shared with the desktop application."""

from contextlib import closing
from dataclasses import asdict
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from .catalog import data_root, file_arrival_date, local_scan_date


WORKSPACE = Path(__file__).resolve().parents[1]
RUN_VALUE = "DentalModelBuilderFolderWatch"


def _inventory(root, storage, destination=None):
    for folder, subfolders, names in os.walk(root):
        subfolders[:] = [
            name for name in subfolders if not name.startswith("DentalBatch_")
            and (Path(folder) / name).resolve() not in (storage, destination)
        ]
        for name in names:
            path = Path(folder) / name
            if path.suffix.lower() != ".stl" or name.startswith("."):
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            yield str(path.resolve()), stat.st_size, stat.st_mtime_ns


class WatchQueue:
    def __init__(self, storage=None):
        self.storage = Path(storage).resolve() if storage is not None else data_root()

    def _connect(self):
        self.storage.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.storage / "watch.sqlite3", timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE IF NOT EXISTS configuration (id INTEGER PRIMARY KEY, root TEXT, settings TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS watch_export (id INTEGER PRIMARY KEY, destination TEXT)")
        db.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY, root TEXT NOT NULL, path TEXT NOT NULL,
            size INTEGER NOT NULL, mtime INTEGER NOT NULL, state TEXT NOT NULL, detail TEXT, arrival_date TEXT,
            UNIQUE(root, path, size, mtime)
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS arrivals (
            root TEXT NOT NULL, path TEXT NOT NULL, scan_date TEXT NOT NULL,
            PRIMARY KEY (root, path)
        )""")
        # Serialise schema upgrades across the watcher and desktop processes.
        for column, kind in (("arrival_date", "TEXT"), ("finished_at", "REAL")):
            if not any(row["name"] == column for row in db.execute("PRAGMA table_info(jobs)")):
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    if not any(row["name"] == column for row in db.execute("PRAGMA table_info(jobs)")):
                        db.execute(f"ALTER TABLE jobs ADD COLUMN {column} {kind}")
        return db

    def configure(self, root, settings, destination=None):
        root = Path(root).resolve()
        if not root.is_dir() or root == self.storage or root.is_relative_to(self.storage):
            raise ValueError("Choose an existing folder outside the internal storage.")
        destination = Path(destination or self.storage / "watch-runs").resolve()
        if destination == root:
            raise ValueError("Choose a separate export folder so exported STL files are not imported again.")
        destination.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            previous = db.execute("SELECT root,destination FROM configuration LEFT JOIN watch_export USING(id) WHERE id=1").fetchone()
            baseline = None
            if not previous or previous["root"] != str(root):
                baseline = root
            elif previous["destination"]:
                old_export = Path(previous["destination"])
                if old_export.is_relative_to(root) and (
                    not destination.is_relative_to(root) or not old_export.is_relative_to(destination)
                ):
                    baseline = old_export
            if baseline is not None:
                existing = list(_inventory(baseline, self.storage, destination))
                db.executemany(
                    "INSERT OR IGNORE INTO jobs(root,path,size,mtime,state) VALUES(?,?,?,?,'baseline')",
                    [(str(root), *version) for version in existing],
                )
                db.executemany(
                    "INSERT OR IGNORE INTO arrivals(root,path,scan_date) VALUES(?,?,?)",
                    [(str(root), path, file_arrival_date(path)) for path, _, _ in existing],
                )
            db.execute("INSERT OR REPLACE INTO configuration VALUES(1,?,?)", (str(root), json.dumps(asdict(settings))))
            db.execute("INSERT OR REPLACE INTO watch_export VALUES(1,?)", (str(destination),))

    def configuration(self, *, with_destination=False):
        if not (self.storage / "watch.sqlite3").exists():
            return None
        with closing(self._connect()) as db:
            row = db.execute("SELECT root,settings,destination FROM configuration LEFT JOIN watch_export USING(id) WHERE id=1").fetchone()
            if row is None:
                return None
            config = (Path(row["root"]), json.loads(row["settings"]))
            if with_destination:
                return (*config, Path(row["destination"] or self.storage / "watch-runs"))
            return config

    def disable(self):
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM configuration")

    def detect(self, previous, root, observed=None):
        config = self.configuration(with_destination=True)
        current = set(_inventory(root, self.storage, config[2] if config else None))
        stable = {version for version in current & previous if version[1]}
        paths = {version[0] for version in current}
        previous_paths = {version[0] for version in previous}
        added, removed = paths - previous_paths, previous_paths - paths
        if observed is not None:
            stable -= observed
        if stable or added or removed:
            with closing(self._connect()) as db, db:
                active = db.execute("SELECT root FROM configuration WHERE id=1").fetchone()
                if active and active["root"] == str(root):
                    date = local_scan_date()
                    db.executemany("DELETE FROM arrivals WHERE root=? AND path=?", [(str(root), path) for path in removed])
                    db.executemany(
                        "INSERT OR IGNORE INTO arrivals(root,path,scan_date) VALUES(?,?,?)",
                        [(str(root), path, date) for path in added],
                    )
                    db.executemany(
                        """INSERT OR IGNORE INTO jobs(root,path,size,mtime,state,arrival_date)
                           VALUES(?,?,?,?,'pending',COALESCE(
                               (SELECT scan_date FROM arrivals WHERE root=? AND path=?), ?
                           ))""",
                        [(str(root), path, size, mtime, str(root), path, date)
                         for path, size, mtime in sorted(stable)],
                    )
        if observed is not None:
            observed.intersection_update(current)
            observed.update(stable)
        return current

    def arrival_date(self, root, path):
        if not (self.storage / "watch.sqlite3").exists():
            return None
        with closing(self._connect()) as db:
            row = db.execute("SELECT scan_date FROM arrivals WHERE root=? AND path=?",
                             (str(Path(root).resolve()), str(Path(path).resolve()))).fetchone()
        return row["scan_date"] if row is not None else None

    def job_arrival_dates(self, jobs):
        with closing(self._connect()) as db:
            dates = {}
            for path, job in jobs.items():
                row = db.execute("SELECT arrival_date FROM jobs WHERE id=?", (job,)).fetchone()
                if row is not None and row["arrival_date"] is not None:
                    dates[path] = row["arrival_date"]
        return dates

    def recent_reports(self):
        if not (self.storage / "watch.sqlite3").is_file():
            return []
        with closing(self._connect()) as db:
            rows = db.execute(
                """SELECT detail FROM jobs WHERE state IN ('done', 'failed') AND detail IS NOT NULL
                   GROUP BY detail ORDER BY MAX(id) DESC LIMIT 30"""
            ).fetchall()
        return [Path(row["detail"]) / "batch_report.json" for row in rows]

    def pending(self, root, *, include_running=False):
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT 1 FROM jobs JOIN configuration USING(root) WHERE state IN (?,?) AND root=? LIMIT 1",
                ("pending", "running" if include_running else "pending", str(root)),
            ).fetchone()
            return row is not None

    def resume(self, root):
        with closing(self._connect()) as db, db:
            db.execute("UPDATE jobs SET state='pending' WHERE state='paused' AND root=?", (str(root),))

    def take(self, root, limit=30):
        config = self.configuration(with_destination=True)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute(
                "SELECT id,path,size,mtime FROM jobs WHERE root=? AND state='pending' ORDER BY id LIMIT ?",
                (str(root), limit),
            ).fetchall()
            jobs = {}
            for row in rows:
                if config and config[2].is_relative_to(root) and Path(row["path"]).is_relative_to(config[2]):
                    db.execute("UPDATE jobs SET state='baseline' WHERE id=?", (row["id"],))
                    continue
                try:
                    stat = Path(row["path"]).stat()
                    current = (stat.st_size, stat.st_mtime_ns) == (row["size"], row["mtime"])
                except OSError:
                    current = False
                db.execute("UPDATE jobs SET state=? WHERE id=?", ("running" if current else "replaced", row["id"]))
                if current:
                    jobs[row["path"]] = row["id"]
            return jobs

    def complete(self, job, state, detail=None):
        with closing(self._connect()) as db, db:
            db.execute("UPDATE jobs SET state=?,detail=?,finished_at=? WHERE id=?",
                       (state, detail, time.time() if state in ("done", "failed") else None, job))

    def activity_since(self, since):
        """Jobs finished after `since` (epoch seconds): what the background watcher did while the window was closed."""
        if not (self.storage / "watch.sqlite3").is_file():
            return []
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT path,state,detail,finished_at FROM jobs WHERE finished_at > ? ORDER BY finished_at", (since,)
            ).fetchall()
        return [dict(row) for row in rows]

    def visible_mode(self):
        """True when the owner chose to see the application open for each detected scan."""
        return (self.storage / "watch_visible.flag").exists()

    def set_visible_mode(self, visible):
        flag = self.storage / "watch_visible.flag"
        self.storage.mkdir(parents=True, exist_ok=True)
        if visible:
            flag.write_text("1", encoding="utf-8")
        else:
            flag.unlink(missing_ok=True)

    def recover(self):
        if (self.storage / "watch.sqlite3").exists():
            with closing(self._connect()) as db, db:
                db.execute("UPDATE jobs SET state='pending' WHERE state='running'")


def _pythonw():
    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")
    return str(windowless if windowless.is_file() else exe)


def start_background():
    command = [_pythonw(), "-m", "dental_model_builder.folder_watch"]
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run",
                            0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, RUN_VALUE, 0, winreg.REG_SZ, subprocess.list2cmdline(command))
    launch_background()


def launch_background():
    subprocess.Popen([_pythonw(), "-m", "dental_model_builder.folder_watch"], cwd=WORKSPACE,
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def remove_background_startup():
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run",
                            0, winreg.KEY_SET_VALUE) as key:
            try:
                winreg.DeleteValue(key, RUN_VALUE)
            except FileNotFoundError:
                pass


def startup_registered():
    if os.name != "nt":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run") as key:
            return bool(winreg.QueryValueEx(key, RUN_VALUE)[0])
    except FileNotFoundError:
        return False


def main():
    from PySide6.QtCore import QCoreApplication, QLockFile

    app = QCoreApplication(sys.argv)
    queue = WatchQueue()
    queue.storage.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(queue.storage / "watcher.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        return
    previous = set()
    observed = set()
    active_root = None
    last_launch = 0.0
    while (config := queue.configuration()) is not None:
        root, _ = config
        if root != active_root:
            previous, active_root = set(), root
            observed.clear()
        previous = queue.detect(previous, root, observed)
        if queue.pending(root, include_running=True) and time.monotonic() - last_launch >= 15:
            desktop = QLockFile(str(queue.storage / "desktop.lock"))
            desktop.setStaleLockTime(0)
            if desktop.tryLock(0):
                desktop.unlock()
                command = [_pythonw(), "-m", "dental_model_builder"]
                if not queue.visible_mode():
                    command.append("--background")
                subprocess.Popen(command, cwd=WORKSPACE)
                last_launch = time.monotonic()
        time.sleep(6)
    lock.unlock()


if __name__ == "__main__":
    main()
