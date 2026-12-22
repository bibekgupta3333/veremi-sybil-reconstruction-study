import re
from dataclasses import dataclass

_ID_RE = re.compile(r"^(?P<file>.+)#(?P<pseudo>-?\d+)-(?P<sender>-?\d+)#(?P<k>.+)$")


@dataclass(frozen=True)
class WindowId:
    """A parsed window id ``<receiver_file>#<sender_pseudo>-<sender>#<window index>``."""

    receiver_file: str
    sender_pseudo: int
    sender: int
    window_index: int

    @property
    def scenario(self) -> str:
        return self.receiver_file.split("/")[0]

    @property
    def run(self) -> str:
        return "/".join(self.receiver_file.split("/")[:2])

    @classmethod
    def parse(cls, text: str | bytes) -> "WindowId":
        if isinstance(text, bytes):
            text = text.decode()
        match = _ID_RE.match(text)
        if match is None:
            raise ValueError(f"unexpected window id: {text}")
        k = match["k"].split("@")[0]
        return cls(match["file"], int(match["pseudo"]), int(match["sender"]), int(k))
