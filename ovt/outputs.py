"""Where each kind of result is saved. An empty setting falls back to the general folder, then to "next to the video"."""
from pathlib import Path

KINDS = ("subs", "project", "video", "audio", "report")


def chosen_folder(settings, kind: str) -> str:
    """The folder the user picked for this kind, or "" (= the default place)."""
    own = (getattr(settings, "dir_" + kind, "") or "").strip()
    if own or kind == "report":
        return own
    return (settings.output_dir or "").strip()


def folder_for(settings, kind: str, default) -> Path:
    d = Path(chosen_folder(settings, kind) or default)
    d.mkdir(parents=True, exist_ok=True)
    return d
