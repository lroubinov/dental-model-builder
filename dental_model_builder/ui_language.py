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
    "Open STL…": "פתח סריקת STL…",
    "Open printable STL for editing…": "פתח מודל לעריכה…",
    "Export STL…": "ייצא STL…",
    "Save last build diagnostics…": "שמור דוח עיבוד אחרון…",
    "Resume engraving draft…": "פתח טיוטת חריטה…",
    "Download the latest version…": "הורדת גרסה עדכנית…",
    "Save model as a local test case…": "שמור מודל כמקרה בדיקה מקומי…",
    "Prepare STL files…": "עבד קובצי STL…",
    "Prepare folder…": "עבד תיקייה…",
    "Batch results…": "תוצאות אצווה…",
    "Stop after current STL": "עצור אחרי הקובץ הנוכחי",
    "Recent Batches…": "אצוות אחרונות…",
    "Watch status…": "מצב מעקב…",
    "Resume paused files": "המשך עיבוד קבצים שהושהו",
    "Stop folder watch": "הפסק מעקב",
    "Open dental scan STL": "פתח סריקת שיניים",
    "Batch results": "תוצאות אצווה",
    "‹ Previous": "‹ הקודם",
    "Next ›": "הבא ›",
    "Exceptions only": "חריגים בלבד",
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
}
_hebrew_to_english = {hebrew: english for english, hebrew in _english_to_hebrew.items()}


def label(text, language):
    if text in _english_to_hebrew:
        return _english_to_hebrew[text] if language == "he" else text
    if text in _hebrew_to_english:
        return text if language == "he" else _hebrew_to_english[text]
    left, sep, right = text.partition(" / ")
    if sep:
        left_he = any("֐" <= char <= "׿" for char in left)
        right_he = any("֐" <= char <= "׿" for char in right)
        if left_he != right_he:
            return left if left_he == (language == "he") else right
    return text
