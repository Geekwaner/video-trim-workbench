"""Check output access using the same process identity as the pipeline."""

import errno
import tempfile
import time
from pathlib import Path


class OutputDirectoryError(ValueError):
    """A run cannot safely create its output files here."""


def require_writable_output(directory: Path) -> None:
    """Exercise both directory and file creation. Never touch an existing artifact."""
    try:
        directory = directory.resolve()
        if any(
            part.lower() in (".secrets", ".git", "remove-commerce-overlays") for part in directory.parts
        ):
            raise OutputDirectoryError(f"不能将私有目录或只读规则包用作输出目录「{directory}」。")
        directory.mkdir(parents=True, exist_ok=True)
        probe = Path(tempfile.mkdtemp(prefix=".workbench-check-", dir=directory))
        try:
            with tempfile.NamedTemporaryFile(dir=probe) as stream:
                stream.write(b"workbench")
                stream.flush()
        finally:
            # Windows can report ERROR_DIR_NOT_EMPTY briefly after delete-on-close.
            # Retry only removal of our empty probe, never remove other files.
            for attempt in range(6):
                try:
                    probe.rmdir()
                    break
                except FileNotFoundError:
                    break
                except OSError as exc:
                    if attempt == 5 or (
                        exc.errno != errno.ENOTEMPTY and getattr(exc, "winerror", None) not in (32, 145)
                    ):
                        raise
                    time.sleep(0.02 * 2**attempt)
    except OSError as exc:
        if isinstance(exc, PermissionError):
            reason = "当前进程没有写入权限。请使用有权限的账户启动工作台，或改用项目下的 runs 目录"
        elif isinstance(exc, (FileExistsError, NotADirectoryError)):
            reason = "路径中有同名文件，请选择文件夹"
        elif exc.errno == errno.ENOSPC:
            reason = "磁盘空间不足，请释放空间或更换导出盘"
        else:
            reason = f"{exc.strerror or exc}，请检查路径和磁盘是否可用"
        raise OutputDirectoryError(f"输出目录「{directory}」不可写。{reason}。") from exc


def output_status(directory: Path) -> dict:
    try:
        require_writable_output(directory)
    except OutputDirectoryError as exc:
        return {"ok": False, "hint": str(exc)}
    return {"ok": True, "hint": f"可写 · {directory}"}
