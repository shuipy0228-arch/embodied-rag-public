from dataclasses import dataclass
import re

TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_-]*|[\u4e00-\u9fff]")
ENTITY = re.compile(r"[A-Z][A-Za-z0-9-]{1,}|[\u4e00-\u9fff]{2,8}")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    title: str
    text: str
    source: str


def tokens(text):
    return [x.lower() for x in TOKEN.findall(text)]
