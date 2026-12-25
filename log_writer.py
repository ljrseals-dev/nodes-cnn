"""Append-only JSONL run log. Standard library only."""
import hashlib, json, subprocess, uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "nogit"

class RunLog:
    def __init__(self, config, log_dir=HERE / "logs"):
        now = datetime.now(timezone.utc)
        self.run_id = uuid.uuid4().hex[:12]
        self.seed = config["seed"]
        blob = json.dumps(config, sort_keys=True).encode()
        self.config_hash = hashlib.sha256(blob).hexdigest()[:16]
        self.commit = git_commit()
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.path = Path(log_dir) / f"run_{now:%Y%m%dT%H%M%S_%fZ}.jsonl"

    def write(self, epoch, loss, val_loss, metric, notes=""):
        row = dict(timestamp=datetime.now(timezone.utc).isoformat(),
                   run_id=self.run_id, config_hash=self.config_hash,
                   epoch=epoch, loss=loss, val_loss=val_loss, metric=metric,
                   seed=self.seed, git_commit=self.commit, notes=notes)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")

if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        log = RunLog({"seed": 0}, d)
        log.write(1, 0.7, 0.69, {"accuracy": 0.5}, "self-test")
        print(log.path.read_text().strip())
