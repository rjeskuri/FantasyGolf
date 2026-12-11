"""Read the league entry form: the candidate pools behind each roster slot's dropdown.

The form is an .xlsx workbook. Each roster slot `E<row>` on the first worksheet carries a `list`
data validation whose `formula1` is a single-column absolute range on that sheet
(`$H$30:$H$32`), and the slot's group number sits in `D<row>` (a number, or text such as `7*`).
The workbook is read with the standard library (zip + XML); docs/design.md describes the frame.
"""

import re
import unicodedata
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import pandas as pd

GROUPS = range(1, 21)
SHEET = "xl/worksheets/sheet1.xml"
STRINGS = "xl/sharedStrings.xml"
# A single-column absolute range on the same sheet: $H$30:$H$32.
POOL = re.compile(r"\$([A-Z]{1,3})\$(\d+):\$\1\$(\d+)")
GROUP_LABEL = re.compile(r"(\d+)(?:\.0+)?\*?")


def name_key(name: str) -> str:
    """A spelling-insensitive key: case, accents, spaces and punctuation are ignored."""
    # Several letters in TOUR names have no ASCII decomposition under NFKD.
    name = name.casefold().translate(str.maketrans({"ø": "o", "ł": "l", "æ": "ae", "ð": "d"}))
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", text)


def read_groups(path: Path) -> pd.DataFrame:
    """One row per candidate (`group`, `entry_name`), ordered by group; ValueError unless the
    groups are exactly 1..20, each pool is a single-column range and no candidate repeats."""
    with ZipFile(path) as book:
        names = set(book.namelist())
        strings = []
        if STRINGS in names:
            strings = [_text(item) for item in ElementTree.fromstring(book.read(STRINGS))]
        sheet = ElementTree.fromstring(book.read(SHEET))
    cells = {}
    for cell in sheet.findall(".//{*}c"):
        kind = cell.get("t")
        if kind == "inlineStr":
            inline = cell.find("{*}is")
            value = None if inline is None else _text(inline)
        else:
            value = cell.findtext("{*}v")
            if value is not None and kind == "s":
                value = strings[int(value)]
        if value is not None:
            cells[cell.get("r")] = value
    records = []
    for validation in sheet.findall(".//{*}dataValidation"):
        slot = re.fullmatch(r"E(\d+)", validation.get("sqref", "").strip())
        if not slot or validation.get("type") != "list":
            continue
        label = GROUP_LABEL.fullmatch(cells.get(f"D{slot[1]}", "").strip())
        if not label:
            raise ValueError(f"Slot E{slot[1]} has no group number in D{slot[1]}")
        group = int(label[1])
        formula = (validation.findtext("{*}formula1") or "").strip()
        pool = POOL.fullmatch(formula)
        if not pool or int(pool[2]) > int(pool[3]):
            raise ValueError(f"Group {group} dropdown is not a single-column range: {formula!r}")
        for row in range(int(pool[2]), int(pool[3]) + 1):
            name = cells.get(f"{pool[1]}{row}", "").strip()
            if name:
                records.append((group, name))
    groups = pd.DataFrame(records, columns=["group", "entry_name"]).astype({"group": "int64"})
    if set(groups["group"]) != set(GROUPS) or groups.duplicated().any():
        raise ValueError("Expected groups 1..20, each with unique candidates")
    return groups.sort_values("group", kind="stable").reset_index(drop=True)


def _text(item: ElementTree.Element) -> str:
    """A shared or inline string: plain text or rich-text runs, never phonetic hints."""
    return "".join(t.text or "" for t in item.findall("{*}t") + item.findall("{*}r/{*}t"))
