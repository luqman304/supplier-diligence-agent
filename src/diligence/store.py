"""Run history in SQLite: feeds the live dashboard and enforces the public spending limits."""

import json
import sqlite3
import statistics
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

SCHEMA = """
create table if not exists runs (
  id text primary key, created_at text not null, client text not null, status text not null,
  payload text not null default '{}', cost_usd real not null default 0, latency_s real not null default 0,
  first_pass_issues integer, final_issues integer, revisions integer, tool_calls integer
);
create index if not exists runs_created on runs (created_at);
"""
DONE = ("awaiting_approval", "approved", "rejected")


def _now() -> datetime:
    return datetime.now(UTC)


class RunStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()

    def create(self, run_id: str, client: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                "insert into runs (id, created_at, client, status) values (?, ?, ?, 'running')",
                (run_id, _now().isoformat(), client),
            )

    def update(self, run_id: str, **fields: object) -> None:
        if "payload" in fields:
            fields["payload"] = json.dumps(fields["payload"], ensure_ascii=False)
        columns = ", ".join(f"{name} = ?" for name in fields)
        with self._lock, self._db:
            self._db.execute(f"update runs set {columns} where id = ?", (*fields.values(), run_id))

    def get(self, run_id: str) -> dict | None:
        with self._lock:
            row = self._db.execute("select * from runs where id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        run = dict(row)
        run.pop("client")
        return {**run, "payload": json.loads(run["payload"])}

    def recent_runs(self, client: str) -> int:
        since = (_now() - timedelta(hours=1)).isoformat()
        with self._lock:
            return self._db.execute(
                "select count(*) from runs where client = ? and created_at > ?", (client, since)
            ).fetchone()[0]

    def spent_today(self) -> float:
        since = _now().replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        with self._lock:
            return self._db.execute(
                "select coalesce(sum(cost_usd), 0) from runs where created_at >= ?", (since,)
            ).fetchone()[0]

    def fail_interrupted(self) -> None:
        """Runs that were executing when the process died can never finish."""
        with self._lock, self._db:
            self._db.execute("update runs set status = 'failed' where status = 'running'")

    def metrics(self) -> dict:
        with self._lock:
            rows = [dict(r) for r in self._db.execute(
                "select created_at, status, cost_usd, latency_s, first_pass_issues, final_issues, revisions, "
                "tool_calls from runs where status != 'running' order by created_at desc limit 200"
            )]
        done = [r for r in rows if r["status"] in DONE]
        latencies = sorted(r["latency_s"] for r in done)
        statuses: dict[str, int] = {}
        for r in rows:
            statuses[r["status"]] = statuses.get(r["status"], 0) + 1
        return {
            "runs": len(rows), "completed": len(done), "statuses": statuses,
            "spent_today_usd": self.spent_today(),
            "mean_cost_usd": statistics.fmean(r["cost_usd"] for r in done) if done else None,
            "p50_latency_s": statistics.median(latencies) if done else None,
            "max_latency_s": latencies[-1] if done else None,
            "first_pass_clean": sum(r["first_pass_issues"] == 0 for r in done) / len(done) if done else None,
            "final_clean": sum(r["final_issues"] == 0 for r in done) / len(done) if done else None,
            "recent": done[:50],
        }
