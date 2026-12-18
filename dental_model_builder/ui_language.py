"""Labels for the desktop workspace. Geometry keys stay independent of language."""

_english_to_hebrew = {
    "Dental Model Builder": "בונה מודלים דנטליים",
    "File": "קובץ",
    "Batch": "אצווה",
    "Folder watch": "מעקב תיקיות",
    "View": "תצוגה",
    "Settings": "הגדרות",
    "Language…": "שפת ממשק…",
    "Catalog…": "קטלוג…",
    "Open scan…": "פתח סריקה…",
    "Open printable for editing…": "פתח מודל לעריכה…",
    "Export…": "ייצא…",
    "Save last build diagnostics…": "שמור דוח עיבוד אחרון…",
    "Resume engraving draft…": "פתח טיוטת חריטה…",
    "Download the latest version…": "הורדת גרסה עדכנית…",
    "Save model as a local test case…": "שמור מודל כמקרה בדיקה מקומי…",
    "Prepare files…": "עבד קבצים…",
    "Prepare folder…": "עבד תיקייה…",
    "Batch results…": "תוצאות אצווה…",
    "Stop after current file": "עצור אחרי הקובץ הנוכחי",
    "Recent Batches…": "אצוות אחרונות…",
    "Watch status…": "מצב מעקב…",
    "Resume paused files": "המשך עיבוד קבצים שהושהו",
    "Stop folder watch": "הפסק מעקב",
    "Open dental scan": "פתח סריקת שיניים",
    "Batch results": "תוצאות אצווה",
    "‹ Previous": "‹ הקודם",
    "Next ›": "הבא ›",
    "Exceptions": "חריגים",
    "Use GPU for tooth recognition": "זיהוי שיניים בכרטיס הגרפי",
    "Hold Shift while selecting": "יש להחזיק SHIFT בזמן הסימון",
    "Allow 3 mm Hollow fallback": "אפשר דופן חלולה בעובי 3 מ״מ כחלופה",
    "Drag a cut-line point": "גרור נקודה בקו החיתוך",
    "Draw a local cut line": "צייר קו חיתוך מקומי",
    "Correct tooth labels": "תיקון סימון שיניים",
    "Apply local corrections": "החל תיקונים מקומיים",
    "Clear pending corrections": "בטל סימונים ממתינים",
    "Load cut stages from scan": "טען שלבי חיתוך מהסריקה",
    "Show model openings": "הצג פתחים במודל",
    "Create printable model": "צור מודל להדפסה",
    "Rebuild repaired scan": "בנה מודל מהסריקה המתוקנת",
    "Export printable STL": "ייצא מודל להדפסה",
    "Export printable": "ייצא מודל להדפסה",
    "Export": "ייצוא",
    "All ready": "כל המוכנים",
    "Export all ready / ייצא את כל המוכנים": "ייצא את כל המוכנים",
    "No ready models are waiting to be exported.": "אין מודלים מוכנים שממתינים לייצוא.",
    "PROCESSING STAGE": "שלב העיבוד",
    "Create a model to run printability checks.": "צור מודל כדי לבדוק את תקינותו להדפסה.",
    "Full Base": "בסיס מלא",
    "Hollow": "בסיס חלול",
    "Horseshoe": "בסיס פרסה",
    "Auto": "אוטומטי",
    "Loaded scan": "סריקה מקורית",
    "Printable model": "מודל להדפסה",
    "Detected teeth": "שיניים שזוהו",
    "Trimmed": "אחרי החיתוך",
    "Cleaned": "אחרי הניקוי",
    "Oriented": "אחרי היישור",
    "Base": "בסיס",
    "Cut comparison": "השוואת חיתוך",
    "Last completed cut": "החיתוך האחרון שהושלם",
    "Color Model": "תצוגת צבע",
    "Retry engraving only": "נסה שוב רק את החריטה",
    "Pick engraving spot": "בחר מקום לחריטה",
    "Drag engraving": "גרור את החריטה",
    "Reset engraving placement": "אפס מיקום חריטה",
    "Both walls": "שתי הדפנות",
    "Left only": "שמאל בלבד",
    "Right only": "ימין בלבד",
    "No scan loaded": "טרם נטענה סריקה",
    "No model loaded": "טרם נטען מודל",
    'UNSAVED': 'לא נשמר',
    'Undo': 'ביטול',
    'Redo': 'ביצוע מחדש',
    'Reset': 'איפוס',
    'Brush': 'מברשת',
    'Lasso': 'לאסו',
    'Delete & fill': 'מחק ומלא',
    'Delete only': 'מחק בלבד',
    'Find & fill hole': 'מצא ומלא פתח',
    'Remove islands': 'הסר איים',
    'Find similar brackets': 'מצא ברקטים דומים',
    'Smooth brush': 'מברשת החלקה',
    'Add': 'הוסף',
    'Clear selection': 'נקה בחירה',
    'Dyntopo': 'טופולוגיה דינמית',
    'Dyntopo target edge length': 'אורך קצה יעד לטופולוגיה דינמית',
    'Refine Method': 'שיטת עידון',
    'Detail Flood Fill': 'החל רמת פירוט על הרשת',
    'Add tooth': 'הוסף שן',
    'Remove added tooth': 'הסר שן שנוספה',
    'Print supports…': 'תמיכות להדפסה…',
    'Add reference model': 'הוסף מודל נוסף',
    'Position model': 'מקם מודל',
    'Model Browser': 'דפדפן מודלים',
    'Tooth placement': 'מיקום שן',
    'Contact map': 'מפת מגעים',
    'Jaw opening preview': 'הדמיית פתיחת לסת',
    'Add articulator': 'הוסף Articulator',
    'Engrave the articulator': 'חרוט על הארטיקולטור',
    'Choose model to edit and position': 'בחר מודל לעריכה ומיקום',
    'Remove from workspace': 'הסר מהמסמך',
    'Edit tooth placement, size and rotation': 'ערוך מיקום, גודל וסיבוב של השן',
    'Toggle visibility': 'הצג או הסתר',
    'Active jaw': 'לסת פעילה',
    'Collapse to toolbar': 'כווץ לסרגל הכלים',
    'Remove model': 'הסר מודל',
    'Remove this model from the current workspace? You can restore it with Undo.': 'להסיר את המודל מסביבת העבודה? אפשר לשחזר אותו באמצעות ביטול.',
    'Remove the active model from the current workspace?': 'להסיר את המודל הפעיל מסביבת העבודה?',
    'Model catalog': 'קטלוג מודלים',
    'Open model': 'פתח מודל',
    'Open jaw pair': 'פתח זוג לסתות',
    'Link two jaws': 'קשר שתי לסתות',
    'Edit details…': 'ערוך פרטים…',
    'Restore file…': 'שחזר קובץ…',
    'Restore file': 'שחזר קובץ',
    'Delete from catalog': 'מחיקה מהקטלוג',
    'Open storage folder': 'פתח תיקיית אחסון',
    'Catalog details': 'פרטי קטלוג',
    'Catalog': 'קטלוג',
    'Search patient, clinic or filename': 'חפש מטופל, מרפאה או שם קובץ',
    'Save': 'שמור',
    'Apply': 'החל',
    'Cancel': 'ביטול פעולה',
    'Preview': 'תצוגה מקדימה',
    'Remove engraving from this half': 'הסר חריטה מהחצי',
    'Open an STL scan to begin': 'פתח סריקת STL כדי להתחיל',
    'SAVED · Document saved.': 'נשמר · המסמך נשמר.',
    'SAVED · Pair saved in the catalog.': 'נשמר · הזוג נשמר בקטלוג.',
    'SAVED · Batch draft saved.': 'נשמר · טיוטת האצווה נשמרה.',
    'Save the current document before switching?': 'לשמור את השינויים במסמך הנוכחי לפני המעבר?',
    'Save document': 'שמירת המסמך',
    'Save pair': 'שמירת זוג',
    'Open document': 'פתיחת מסמך',
    'Open document from catalog': 'פתיחת מסמך מהקטלוג',
    'Close document': 'סגירת מסמך',
    'Close model': 'סגירת המודל',
    'Remove jaw from workspace': 'הסרת לסת מהמסמך',
    'Loading STL': 'טוען STL',
    'Scan ready': 'הסריקה מוכנה',
    'Original scan ready': 'הסריקה המקורית מוכנה',
    'Load failed': 'הטעינה נכשלה',
    'Could not open scan': 'לא ניתן לפתוח את הסריקה',
    'Build failed': 'בניית המודל נכשלה',
    'Could not create model': 'לא ניתן ליצור מודל',
    'Batch build failed': 'בניית האצווה נכשלה',
    'Batch build failed · see Model Check for the reason': 'בניית האצווה נכשלה · הסיבה מופיעה בבדיקת המודל',
    'Batch models': 'מודלי האצווה',
    'Open saved Batch': 'פתח אצווה שמורה',
    'Delete Batch…': 'מחק אצווה…',
    'Open from file…': 'פתח מקובץ…',
    'Open Batch': 'פתח אצווה',
    'Delete Batch': 'מחק אצווה',
    'Batch report': 'דוח אצווה',
    'Batch export': 'ייצוא אצווה',
    'Batch draft': 'טיוטת אצווה',
    'Batch review': 'סקירת אצווה',
    'Unsaved Batch edits': 'עריכות אצווה שלא נשמרו',
    'Watch settings': 'הגדרות מעקב',
    'Folder watch stopped.': 'מעקב התיקיות הופסק.',
    'Choose folder': 'בחר תיקייה',
    'Browse…': 'עיון…',
    'Gizmo': 'גיזמו',
    'Opening': 'פתח',
    'Fill type': 'סוג מילוי',
    'Fill selected holes': 'מלא פתחים מסומנים',
    'Review bracket candidates': 'סקור ברקטים שזוהו',
    'Remove & fill selected': 'הסר ומלא אזורים מסומנים',
    'Printability check': 'בדיקת תקינות להדפסה',
    'Printable model edit': 'עריכת מודל להדפסה',
    'Printable edit could not be applied': 'לא ניתן להחיל את העריכה במודל',
    'Repair case': 'מקרה תיקון',
    'Approved': 'אושר',
    'Automatic cut approved': 'החיתוך האוטומטי אושר',
    'Rebuild failed': 'הבנייה מחדש נכשלה',
    'Export complete': 'הייצוא הושלם',
    'Export failed': 'הייצוא נכשל',
    'Export pair': 'ייצוא זוג',
    'Articulator engraving': 'חריטה על Articulator',
    'Tooth library': 'ספריית שיניים',
    'No STL crowns were found in the library subfolders.': 'לא נמצאו קובצי STL של כתרים בתיקיות הספרייה.',
    'Choose two distinct points across the gap.': 'בחר שתי נקודות נפרדות משני צדי המרווח.',
    'Choose background color': 'צבע רקע לתצוגה',
    'Default': 'ברירת מחדל',
    'Open crash diagnostics folder': 'פתח תיקיית אבחון קריסות',
    'Check for updates…': 'בדוק עדכונים…',
    'Updates': 'עדכונים',
    'Could not check for updates.': 'בדיקת העדכונים נכשלה.',
    'The update could not be downloaded.': 'הורדת העדכון נכשלה.',
    'The downloaded installer is incomplete or invalid.': 'קובץ ההתקנה שהורד פגום או חלקי.',
    'Could not start the installer.': 'לא ניתן להפעיל את המתקין.',
    'Open the download page': 'פתח את דף ההורדה',
    'Undo layer removal': 'בטל הסרת שכבה',
    'Redo layer removal': 'בצע שוב הסרת שכבה',
    'Add reference STL': 'הוסף מודל ייחוס',
    'Choose source': 'בחר מקור',
    'Choose tooth': 'בחר שן',
    'Upper': 'עליונה',
    'Lower': 'תחתונה',
    'Choose jaw': 'בחר לסת',
    'Upper jaw': 'לסת עליונה',
    'Lower jaw': 'לסת תחתונה',
    'Full pair': 'כל הזוג',
    'Patient': 'מטופל',
    'Scan date': 'תאריך סריקה',
    'Jaw': 'לסת',
    'Clinic': 'מרפאה',
    'Processed': 'תאריך עיבוד',
    'Size': 'גודל',
    'Model type': 'סוג מודל',
    'All clinics': 'כל המרפאות',
    'Unassigned clinic': 'מרפאה לא משויכת',
    'Text': 'טקסט',
    'Height': 'גובה',
    'Depth': 'עומק',
    'Font': 'גופן',
    'Fit to the wall': 'התאמה לדופן',
    'Connector half': 'חצי המחבר',
    'Choose export folder for the pair': 'בחר תיקיית ייצוא לזוג',
    'Wait for the current operation to finish before saving.': 'המתן לסיום הפעולה הנוכחית לפני שמירה.',
    'Wait for the current operation to finish before closing.': 'המתן לסיום הפעולה הנוכחית לפני סגירה.',
    'Wait for the current operation to finish before opening a document.': 'המתן לסיום הפעולה הנוכחית לפני פתיחת מסמך.',
    'Accept or cancel the tooth edit before saving.': 'אשר או בטל את עריכת השן לפני השמירה.',
    'Both upper and lower printable jaws must be loaded to save the pair.': 'יש להציג לסת עליונה ותחתונה מזוהות כדי לשמור את הזוג.',
    'Add the articulator before engraving a name.': 'הוסף Articulator לפני חריטת שם.',
    'Hold Shift to mark a brush selection.': 'סימון מברשת',
    'Hold Shift to draw a lasso selection.': 'בחירה עם קו מסביב',
    'Delete the selected area and fill the opening.': 'מחק את האזור המסומן ומלא את הפתח החדש',
    'Delete the marked triangles and leave the opening.': 'מחק רק את המשולשים המסומנים, בלי למלא את הפתח.',
    'Find an opening in the model and choose which one to fill.': 'מצא פתחים במודל ובחר איזה פתח למלא.',
    'Remove components detached from the main mesh.': 'הסר חלקים מנותקים מהרשת של המודל',
    'Smooth the brushed surface.': 'החלקה במברשת',
    'Add volume around the cursor. Hold Shift while brushing.': 'הוסף נפח מקומי סביב המברשת. החזק Shift בזמן משיחה.',
    'Preview tooth and gum colors.': 'תצוגה צבעונית להדמיית שיניים בגוון A2 וחניכיים',
    'Full Base is solid, so it has no wall thickness. This setting will be enabled for Hollow models.': 'בסיס מלא הוא מוצק. הגדרת עובי דופן זמינה למודלים חלולים.',
    'Wait for the current model build to finish.': 'המתן לסיום בניית המודל הנוכחי.',
    'There are no STL files in that folder.': 'אין קובצי STL בתיקייה הזו.',
    'Build a model first.': 'צור מודל תחילה.',
    'Build diagnostics': 'אבחון בניית מודל',
    'Select a printable model before positioning it in a pair.': 'בחר מודל הדפסה בתצוגה עם מודל נוסף לפני שינוי המיקום.',
    'Continue without saving': 'המשך בלי לשמור',
    'Opacity': 'אטימות',
    'Layer': 'שכבה',
    'All': 'הכול',
    'Move': 'הזזה',
    'Rotate': 'סיבוב',
    'Scale': 'שינוי גודל',
    'Hidden': 'מוסתר',
    'Subtract': 'החסר',
    'Model': 'מודל',
    'Backup': 'גיבוי',
    'Batch date': 'תאריך אצווה',
    'First scan': 'סריקה ראשונה',
    'Models': 'מודלים',
    'Ready': 'מוכן',
    'Review': 'לבדיקה',
    'Failed': 'נכשל',
    'Exported': 'יוצא',
    'Status': 'מצב',
    'Recognition': 'זיהוי',
    'Cut': 'חיתוך',
    'Engraving': 'חריטה',
    'Validation': 'אימות',
    'Total': 'סה״כ',
    'STL files': 'קובצי STL',
    'Choose how to continue': 'בחר איך להמשיך',
    'Discard changes': 'וותר על השינויים',
    'Replace the current workspace?': 'להחליף את סביבת העבודה הנוכחית?',
}
import re

from .ui_language_extra import EXTRA as _EXTRA
from .ui_language_extra import TEMPLATES as _TEMPLATES

from .ui_language_more import MORE as _MORE
from .ui_language_more import MORE_TEMPLATES as _MORE_TEMPLATES
from .ui_language_more import REVERSE_ONLY as _REVERSE_ONLY

_english_to_hebrew.update(_EXTRA)
_english_to_hebrew.update(_MORE)
_TEMPLATES = {**_TEMPLATES, **_MORE_TEMPLATES}
_hebrew_to_english = {hebrew: english for english, hebrew in _english_to_hebrew.items()}
_hebrew_to_english.update(_REVERSE_ONLY)
_current = "en"
_compiled_templates = None


def set_language(language):
    global _current
    _current = "he" if language == "he" else "en"


def tr(text):
    """Translate `text` into the language chosen in the interface; unknown text is returned unchanged."""
    return label(text, _current) if isinstance(text, str) and text else text


def _compile_templates():
    compiled = []
    for english, hebrew in _TEMPLATES.items():
        for source, target, target_language in ((english, hebrew, "he"), (hebrew, english, "en")):
            pattern = re.escape(source).replace(re.escape("{}"), "(.+?)")
            compiled.append((re.compile(pattern, re.S), target, target_language))
    compiled.sort(key=lambda item: -len(item[0].pattern))  # the most specific template wins
    return compiled


def _from_template(text, language):
    global _compiled_templates
    if _compiled_templates is None:
        _compiled_templates = _compile_templates()
    for pattern, target, target_language in _compiled_templates:
        if target_language != language:
            continue
        match = pattern.fullmatch(text)
        if match:
            parts = iter(label(group, language) for group in match.groups())
            return re.sub(r"\{\}", lambda _m: next(parts), target)
    return None


def label(text, language):
    source = getattr(text, "source", text)
    result = _label(str(source), language)
    return Translated(result, source) if isinstance(source, str) else result


class Translated(str):
    """A translated text that remembers the text it came from, so a later language change starts from the original."""

    def __new__(cls, value, source):
        item = super().__new__(cls, value)
        item.source = str(source)
        return item


def _label(text, language):
    if text in _english_to_hebrew:
        return _english_to_hebrew[text] if language == "he" else text
    if text in _hebrew_to_english:
        return text if language == "he" else _hebrew_to_english[text]
    templated = _from_template(text, language)
    if templated is not None:
        return templated
    left, sep, right = text.partition(" / ")
    if sep:
        left_he = any("֐" <= char <= "׿" for char in left)
        right_he = any("֐" <= char <= "׿" for char in right)
        if left_he != right_he:
            return left if left_he == (language == "he") else right
    return _by_sentence(text, language)


def _by_sentence(text, language):
    """Translate a message built from several sentences, one sentence at a time."""
    pieces = re.split(r"((?<=[.?!])\s+|\n+)", text)
    if len(pieces) < 3:
        return text
    changed = False
    for index in range(0, len(pieces), 2):
        core = pieces[index].strip()
        if not core:
            continue
        lead = pieces[index][:len(pieces[index]) - len(pieces[index].lstrip())]
        translated = label(core, language)
        if translated != core:
            pieces[index] = lead + translated
            changed = True
    return "".join(pieces) if changed else text
