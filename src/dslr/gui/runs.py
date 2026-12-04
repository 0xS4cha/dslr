from dataclasses import dataclass, field

from ..experiment import RunResult
from .theme import SeriesStyle, Theme


@dataclass
class Run:
    id: str
    name: str
    style: SeriesStyle
    result: RunResult


@dataclass
class RunStore:
    """Runs kept in server memory: the dashboard is a single-user local tool."""

    theme: Theme
    max_runs: int
    runs: dict[str, Run] = field(default_factory=dict)
    counter: int = 0

    def add(self, label: str, result: RunResult) -> Run:
        """Store a run with a free style; raise ValueError when full."""
        used = {run.style for run in self.runs.values()}
        free = [s for s in self.theme.runs[: self.max_runs] if s not in used]
        if len(self.runs) >= self.max_runs or not free:
            raise ValueError(f"{self.max_runs} runs max: delete one to compare a new one")
        self.counter += 1
        rid = f"r{self.counter}"
        name = label.strip() if label and label.strip() else f"R{self.counter} {result.params.optimizer}"
        run = Run(rid, name, free[0], result)
        self.runs[rid] = run
        return run

    def remove(self, rid: str) -> None:
        """Delete a run if it exists."""
        self.runs.pop(rid, None)

    def clear(self) -> None:
        """Delete every run."""
        self.runs.clear()

    def ordered(self) -> list[Run]:
        """Runs in training order."""
        return list(self.runs.values())
