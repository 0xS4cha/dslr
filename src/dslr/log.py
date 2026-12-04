import logging
import os
import sys
from typing import TextIO

PACKAGE = "dslr"

RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
LEVEL_STYLES = {
    logging.DEBUG: ("DEBUG", "\033[35m"),
    logging.INFO: ("INFO", "\033[36m"),
    logging.WARNING: ("WARN", "\033[33m"),
    logging.ERROR: ("ERROR", "\033[31m"),
    logging.CRITICAL: ("FATAL", "\033[1;37;41m"),
}


def _supports_color(stream: TextIO) -> bool:
    """Tell whether stream should get ANSI colors, honouring NO_COLOR and FORCE_COLOR."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return hasattr(stream, "isatty") and stream.isatty()


class PrettyFormatter(logging.Formatter):
    """Log formatter printing 'time LEVEL name message', optionally colored."""

    def __init__(self, color: bool) -> None:
        """Create the formatter, emitting ANSI colors only if color is true."""
        super().__init__()
        self.color = color

    def _paint(self, text: str, style: str) -> str:
        """Wrap text in the given ANSI style if colors are enabled."""
        return f"{style}{text}{RESET}" if self.color else text

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record, coloring the level and warning/error messages."""
        label, style = LEVEL_STYLES.get(record.levelno, (record.levelname, ""))
        time = self._paint(self.formatTime(record, "%H:%M:%S"), DIM)
        level = self._paint(f"{label:<5}", BOLD + style)
        name = record.name.removeprefix(f"{PACKAGE}.")
        name = self._paint(f"{name:<8}", DIM)
        message = record.getMessage()
        if record.levelno >= logging.WARNING:
            message = self._paint(message, style)
        line = f"{time} {level} {name} {message}"
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def setup_logging(level: int = logging.INFO, stream: TextIO = sys.stderr) -> None:
    """Route all logs to stream at the given level, replacing existing handlers."""
    handler = logging.StreamHandler(stream)
    handler.setFormatter(PrettyFormatter(color=_supports_color(stream)))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)