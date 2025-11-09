from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence, Tuple, List


def _as_path_list(
    candidate_paths: str | Path | Sequence[str | Path],
    base_dir: Path | None = None,
) -> List[Path]:
    """
    Normalize an incoming path specification into a list of Path objects.

    Args:
        candidate_paths: A single path or an iterable of paths.
        base_dir: Optional base directory to resolve relative paths against.

    Returns:
        Normalized list of resolved Path objects.
    """
    if isinstance(candidate_paths, (str, Path)):
        paths = [candidate_paths]
    else:
        paths = list(candidate_paths)

    resolved_paths: List[Path] = []
    for raw_path in paths:
        path_obj = Path(raw_path)
        if not path_obj.is_absolute() and base_dir is not None:
            path_obj = base_dir / path_obj
        resolved_paths.append(path_obj.expanduser().resolve())
    return resolved_paths


def resolve_data_directories(
    data_config: dict,
    default_dir: str | Path,
) -> Tuple[Path, List[Path]]:
    """
    Resolve dataset directories from a data configuration block.

    Supports multiple usage patterns:
      * Legacy ``data_dir`` pointing to a single directory.
      * ``paths`` list containing absolute or relative directories.
      * ``include_all_parts``/``parts_glob`` to automatically include sibling ``part_*`` directories.
      * ``base_dir`` override to control where relative paths/globs are resolved.

    Args:
        data_config: The ``data`` section of a configuration file.
        default_dir: Fallback directory used when ``data_dir`` is not provided.

    Returns:
        A tuple of ``(base_directory, [data_directories...])``.

    Raises:
        FileNotFoundError: If no valid directories can be resolved.
    """
    data_config = data_config or {}

    primary_dir = Path(data_config.get("data_dir", default_dir)).expanduser().resolve()

    base_dir_config = data_config.get("base_dir")
    if base_dir_config:
        base_dir = Path(base_dir_config).expanduser().resolve()
    else:
        # If the primary path already points to a specific part directory (e.g. part_1),
        # use its parent as the base so that sibling parts can be discovered.
        base_dir = primary_dir.parent if primary_dir.name.startswith("part_") else primary_dir

    paths_key = data_config.get("paths") or data_config.get("directories")
    include_all_parts = data_config.get("include_all_parts", False)
    parts_glob = data_config.get("parts_glob")

    resolved_dirs: List[Path] = []

    if paths_key:
        resolved_dirs = _as_path_list(paths_key, base_dir=base_dir)
    else:
        if parts_glob or include_all_parts:
            pattern = parts_glob or "part_*"
            search_root = base_dir
            if not search_root.exists():
                raise FileNotFoundError(f"Base directory does not exist: {search_root}")
            resolved_dirs = sorted(
                p for p in search_root.glob(pattern) if p.is_dir()
            )
        # Fallback to the primary directory if nothing else was discovered.
        if not resolved_dirs:
            resolved_dirs = [primary_dir]

    # Filter out any non-existing directories while keeping track of the first valid entry.
    existing_dirs = []
    for path in resolved_dirs:
        if path.exists():
            existing_dirs.append(path.resolve())

    if not existing_dirs:
        raise FileNotFoundError(
            "No valid data directories found. Checked: "
            + ", ".join(str(p) for p in resolved_dirs)
        )

    # Ensure deterministic ordering for reproducibility.
    existing_dirs = sorted(existing_dirs)

    return base_dir.resolve(), existing_dirs



