"""Every user-visible literal in the code has a translation in both interface languages."""
import ast
import re
from pathlib import Path

from dental_model_builder import ui_language as language

SOURCE = Path(__file__).resolve().parents[1] / "dental_model_builder"
HEBREW = re.compile("[֐-׿]")
LATIN = re.compile("[A-Za-z]{3,}")
QUIET_CALLS = {"debug", "info", "warning", "error", "exception", "getLogger", "write", "setProperty", "property",
               "setObjectName", "get", "value", "setValue", "add_argument", "startswith", "endswith", "replace", "join",
               "split", "format", "encode", "decode", "open", "Path", "with_suffix", "glob", "rglob", "compile", "match",
               "search", "sub", "findall", "fullmatch", "getattr", "hasattr", "setattr", "isinstance", "index", "count",
               "pop", "setdefault", "append", "extend"}
# Literals that are not interface text: SQL, command line help, style sheets, fonts, folder names, model type keys
# and proper names of other programs.
NOT_INTERFACE_TEXT = {
    "Batch reports", "Dental Library", "Failure cases", "BEGIN IMMEDIATE", "Cohen Dana", "Standing {}", "CHITUBOX Pro",
    "Lychee Slicer", "Segoe UI", "Segoe UI Symbol", "WARNING: {}", "Batch: {}{}", "Articulator · {}",
    "Batch {}% · {}", "SELECT id, jaw FROM models WHERE id IN (?, ?)", "Dental Model Builder desktop · Python {}\n",
    "QToolBar { border: 0; padding: 0; margin: 0; spacing: 0; }",
}
NOT_INTERFACE_MODULES = {"cli.py", "folder_watch.py"}
MOJIBAKE = ("ג€", "ֲ")


def _literals():
    for path in sorted(SOURCE.glob("*.py")):
        if path.name.startswith("ui_language") or path.name == "help_texts.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        skip = set()
        for node in ast.walk(tree):
            if (isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module)) and node.body
                    and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant)):
                skip.add(id(node.body[0].value))
            if isinstance(node, ast.JoinedStr):
                skip.update(id(part) for part in node.values if isinstance(part, ast.Constant))
            if isinstance(node, ast.Call):
                name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                if name in QUIET_CALLS:
                    skip.update(id(arg) for arg in node.args if isinstance(arg, ast.Constant))
            if isinstance(node, (ast.Raise, ast.Compare, ast.Subscript)):
                skip.update(id(part) for part in ast.walk(node) if isinstance(part, ast.Constant))
        for node in ast.walk(tree):
            text = None
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
                text = node.value
            elif isinstance(node, ast.JoinedStr):
                text = "".join(part.value if isinstance(part, ast.Constant) else "{}" for part in node.values)
            if text:
                yield path.name, node.lineno, text


def test_english_interface_text_has_a_hebrew_translation():
    language.set_language("he")
    missing = []
    for module, line, text in _literals():
        if (HEBREW.search(text) or not LATIN.search(text) or module in NOT_INTERFACE_MODULES
                or text in NOT_INTERFACE_TEXT or len(text) > 400 or " " not in text.strip()):
            continue
        if not re.match(r"^[A-Z][A-Za-z ,.:;()'\-–·/&…!?%0-9{}]*$", text) or text.endswith((".py", ".stl", ".json")):
            continue
        if language.tr(text) == text:
            missing.append(f"{module}:{line} {text[:80]!r}")
    language.set_language("en")
    assert not missing, missing[:15]


def test_hebrew_interface_text_has_an_english_translation():
    language.set_language("en")
    missing = []
    for module, line, text in _literals():
        if not HEBREW.search(text) or any(mark in text for mark in MOJIBAKE):
            continue
        if " / " in text and LATIN.search(text.split(" / ")[0]):
            continue  # a bilingual pair
        for sentence in re.split(r"(?<=[.?!])\s+|\s*\n+\s*", text):
            sentence = sentence.strip(" \t·")
            if HEBREW.search(sentence) and len(sentence) > 1 and language.tr(sentence) == sentence:
                if sentence not in {"עברית", "עליונה עליון", "תחתונה תחתון", "Smooth · החלקה", "Flatten · השטחה"}:
                    missing.append(f"{module}:{line} {sentence[:80]!r}")
    assert not missing, missing[:15]
