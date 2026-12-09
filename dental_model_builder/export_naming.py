"""Template for exported file names, e.g. "{patient}_{date}_{jaw}"."""
import re
from datetime import date as _date
from pathlib import Path

DEFAULT_TEMPLATE = "{patient}_{jaw}"
TOKENS = ("patient", "date", "jaw", "type", "source")


def render_name(template, *, patient="", jaw=None, date=None, model_type="", source=""):
    """Return a file stem. Unknown tokens are left out, empty parts do not leave doubled separators."""
    values = {"patient": patient or "", "date": date or _date.today().isoformat(),
              "jaw": (jaw or "").upper(), "type": (model_type or "").lower().replace(" ", "-"),
              "source": Path(source).stem if source else ""}
    text = re.sub(r"\{(\w+)\}", lambda m: values.get(m[1], ""), template or DEFAULT_TEMPLATE)
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text)
    text = re.sub(r"([_ -])[_ -]+", r"\1", text).strip(" ._-")
    return text or "model"
