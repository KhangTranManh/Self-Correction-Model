"""Durable conservative cohort reservations; trusted operator must retain outputs/."""
from contextlib import closing
import re
import sqlite3
from gpu_bootstrap import ROOT, digest

FIELDS = ('task_manifest_sha256', 'heldout_manifest_sha256', 'prompt_config_sha256')


class Budget:
    def __init__(self, lock):
        scope = {k: lock[k] for k in FIELDS}
        if any(not isinstance(v, str) or not re.fullmatch('[0-9a-f]{64}', v) for v in scope.values()):
            raise ValueError('invalid locked cohort scope')
        self.scope = digest(scope)
        self.path = ROOT / 'outputs' / '.p17-cohort-budget.sqlite3'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # FULL synchronous rollback journal fsyncs the reservation before dispatch.
        with closing(self.connect()) as db:
            db.execute('CREATE TABLE IF NOT EXISTS reservations (cohort TEXT NOT NULL, calls INTEGER NOT NULL CHECK(calls=1), tokens INTEGER NOT NULL CHECK(tokens=2048))')
            db.commit()

    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute('PRAGMA synchronous=FULL')
            return db
        except BaseException:
            db.close()
            raise

    def reserve(self):
        db = self.connect()
        try:
            db.execute('BEGIN IMMEDIATE')
            calls, tokens = db.execute('SELECT COALESCE(SUM(calls),0), COALESCE(SUM(tokens),0) FROM reservations WHERE cohort=?', (self.scope,)).fetchone()
            if calls + 1 > 120 or tokens + 2048 > 245760:
                raise ValueError('cohort budget exhausted')
            db.execute('INSERT INTO reservations VALUES (?,1,2048)', (self.scope,))
            db.commit()
        finally:
            db.close()
        # Never refund: errors, lost responses and crashes remain fully charged.
