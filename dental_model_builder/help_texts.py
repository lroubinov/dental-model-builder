"""Help and About texts in both interface languages."""

ABOUT = {
    "en": (
        "Dental Model Builder turns intraoral STL scans into clean, printable dental models. It recognizes the "
        "teeth, trims the gingival margin and builds hollow, horseshoe or full-base models, then checks that "
        "every model is closed and ready to print.\n\n"
        "It also repairs holes, sculpts the surface, engraves patient names, adds library teeth, pairs the jaws "
        "with an occlusion preview, and processes whole folders of scans in a batch or in the background."
    ),
    "he": (
        "בונה מודלים דנטליים הופך סריקות STL תוך־פיות למודלים נקיים להדפסה. הוא מזהה את השיניים, חותך בגבול "
        "החניכיים ובונה מודלים חלולים, בצורת פרסה או עם בסיס מלא, ובודק שכל מודל סגור ומוכן להדפסה.\n\n"
        "הוא גם מתקן חורים, מפסל את המשטח, חורט שמות מטופלים, מוסיף שיניים מהספרייה, מצמיד לסתות עם תצוגת סגר, "
        "ומעבד תיקיות שלמות של סריקות באצווה או ברקע."
    ),
}

HELP_EN = """
<h2>Dental Model Builder · Help</h2>
<h3>Getting started</h3>
<ol>
  <li><b>Open scan…</b> (Ctrl+O) loads an intraoral STL. <b>Open printable for editing…</b> opens a finished model.
      You can also drag a file into the window.</li>
  <li>Choose the model type (Hollow, Horseshoe or Full Base) and press <b>Create model</b>.</li>
  <li>Review the result, then <b>Export</b> (Ctrl+E). Save (Ctrl+S) keeps the model in the catalog.</li>
</ol>
<h3>Editing tools (right-hand column)</h3>
<ul>
  <li><b>Brush / Lasso</b>: hold <b>Shift</b> and paint or draw to select an area. Delete, Delete &amp; Fill, Fill and
      Retainer spacer appear once something is selected.</li>
  <li><b>Trace retainer</b>: click a point on a retainer wire and then more points along it; a red band follows the wire.
      Right-click or Enter finishes, then choose how far to widen the band over the tooth surface and the spacer
      thickness. Hold Shift to paint with the Brush instead.</li>
  <li><b>Smooth / Add</b>: hold <b>Shift</b> and drag over the model. Strength, Hardness and Auto Smooth are the sliders.
      Alt polishes, Ctrl subtracts. Add levels its ridges when you release the mouse.</li>
  <li><b>Add tooth</b>: pick a library tooth, click three points (both neighbors, then the gum), adjust with the gizmo and attach.</li>
  <li><b>Engraving</b>: type the patient name, optionally pick a spot on the model, and choose engraved or raised letters.</li>
  <li><b>Color Model</b> previews gums and teeth in a natural shade.</li>
</ul>
<h3>Panels</h3>
<p>Every panel docks to any edge or floats, and remembers its place. <b>View &gt; Reset panel layout</b> restores the defaults.
   The Model Browser shows all loaded models, their opacity and visibility.</p>
<h3>Batch and Folder watch</h3>
<p><b>Batch</b> prepares many scans at once and keeps a report you can reopen. <b>Folder watch</b> watches a folder and
   builds new scans in the background and shows a report the next time you open the application. Failed models can be
   saved for diagnosis (Settings).</p>
<h3>Exporting to a slicer</h3>
<p><b>All ready</b> exports every model that needs no review. Tick <b>Slicer</b> next to it to open the files in your slicer.
   Choose the slicer, the file name template and automatic export after each Batch under
   <b>Settings &gt; Export settings</b>. Printing is never started automatically.</p>
<h3>Updates and language</h3>
<p><b>Settings &gt; Check for updates</b> looks for a new version. You can turn automatic checks off there.
   <b>Settings &gt; Language</b> switches the whole interface between Hebrew and English.</p>
<h3>Tips</h3>
<ul>
  <li>UNSAVED appears at the top left of the work window until the model is saved.</li>
  <li>Hover over any icon to see what it does.</li>
</ul>
"""

HELP_HE = """
<div dir="rtl" style="text-align: right;">
<h2>בונה מודלים דנטליים · עזרה</h2>
<h3>התחלה מהירה</h3>
<ol>
  <li><b>פתח סריקה…</b> (Ctrl+O) טוען STL תוך־פיות. <b>פתח מודל לעריכה…</b> פותח מודל גמור.
      אפשר גם לגרור קובץ לחלון.</li>
  <li>בחר סוג מודל (Hollow, Horseshoe או Full Base) ולחץ <b>צור מודל</b>.</li>
  <li>בדוק את התוצאה ואז <b>ייצוא</b> (Ctrl+E). שמירה (Ctrl+S) שומרת את המודל בקטלוג.</li>
</ol>
<h3>כלי עריכה (העמודה בצד)</h3>
<ul>
  <li><b>Brush / Lasso</b>: החזק <b>Shift</b> וצבע או צייר כדי לבחור אזור. מחיקה, מחיקה ומילוי, מילוי ומרווח קיבוע
      מופיעים אחרי שנבחר משהו.</li>
  <li><b>Trace retainer</b>: לחץ על נקודה בחוט הקיבוע ואז על נקודות נוספות לאורכו, ורצועה אדומה תלך אחריו.
      קליק ימני או Enter מסיימים, ואז בוחרים עד כמה להרחיב את הרצועה על משטח השן ומה עובי המרווח.
      Shift מחזיר את המברשת.</li>
  <li><b>החלקה / הוספה</b>: החזק <b>Shift</b> וגרור על המודל. עוצמה, קשיחות והחלקה אוטומטית הם הסליידרים.
      Alt מלטש ו־Ctrl מחסיר. ההוספה מיישרת את הרכסים שלה כשמשחררים את העכבר.</li>
  <li><b>הוספת שן</b>: בחר שן מהספרייה, לחץ שלוש נקודות (שני השכנים ואז החניכיים), כוון עם הגיזמו וחבר.</li>
  <li><b>חריטה</b>: הקלד את שם המטופל, אפשר לבחור מקום על המודל, ולבחור אותיות חרוטות או בולטות.</li>
  <li><b>תצוגת צבע</b> מציגה חניכיים ושיניים בגוון טבעי.</li>
</ul>
<h3>חלוניות</h3>
<p>כל חלונית נצמדת לכל קצה או צפה, ושומרת את מקומה. <b>תצוגה &gt; איפוס פריסת חלוניות</b> מחזיר את ברירות המחדל.
   דפדפן המודלים מציג את כל המודלים הטעונים, את השקיפות והנראות שלהם.</p>
<h3>אצווה ומעקב תיקיות</h3>
<p><b>אצווה (Batch)</b> מכינה סריקות רבות בבת אחת ושומרת דוח שאפשר לפתוח שוב. <b>מעקב תיקיות</b> עוקב אחרי תיקייה,
   בונה סריקות חדשות ברקע ומציג דוח בפעם הבאה שתפתח את התוכנה. מודלים שנכשלו אפשר לשמור לאבחון (בהגדרות).</p>
<h3>ייצוא לתוכנת חיתוך</h3>
<p>הכפתור <b>כל המוכנים</b> מייצא כל מודל שלא דורש בדיקה. סמן ליד הכפתור את <b>Slicer</b> כדי לפתוח את הקבצים
   בתוכנת החיתוך שלך. את תוכנת החיתוך, תבנית שם הקובץ וייצוא אוטומטי אחרי כל אצווה בוחרים ב־
   <b>הגדרות &gt; הגדרות ייצוא</b>. ההדפסה אף פעם לא מתחילה אוטומטית.</p>
<h3>עדכונים ושפה</h3>
<p><b>הגדרות &gt; בדוק עדכונים</b> מחפש גרסה חדשה, ושם אפשר לכבות את הבדיקה האוטומטית.
   <b>הגדרות &gt; שפת ממשק</b> מחליפה את כל הממשק בין עברית לאנגלית.</p>
<h3>טיפים</h3>
<ul>
  <li>UNSAVED מופיע בפינה השמאלית העליונה של חלון העבודה עד שהמודל נשמר.</li>
  <li>רחף מעל כל אייקון כדי לראות מה הוא עושה.</li>
</ul>
</div>
"""

HELP = {"en": HELP_EN, "he": HELP_HE}

# Failure report: cause -> (what happened, what to do).
FAILURE_CAUSES = {
    "en": {
        "hole": ("There is a hole or a pocket in the scan that is too large or too irregular to close automatically.",
                 "Rescan the marked place, or open the model and close the hole with Find & fill hole."),
        "fragment": ("Cutting the gum left a piece that is not connected to the arch. This is usually scanner debris, or a "
                     "tooth with no scanned gum around it.",
                     "Delete the loose piece with Remove islands. If it is a real tooth, scan the gum around it again."),
        "fold": ("The gum edge folds over itself, usually because cheek, tongue or loose gum was scanned beside the teeth.",
                 "Delete the extra soft tissue near the marked place with Brush or Lasso and build again."),
        "cavity": ("The hollow inside of the model could not be formed as one open space.",
                   "Try a thinner wall, a different gingival margin, or Full Base."),
        "recognition": ("The teeth were not recognized well enough to place the cut.",
                        "Check that the whole arch was scanned, then build again. Teeth can also be marked by hand."),
        "engraving": ("The model was built, but the name could not be engraved safely.",
                      "Choose another place, a smaller text or raised letters."),
        "closed": ("The finished model was not completely closed, so it is not safe to print.",
                   "Build again with a different gingival margin, or clean the scan edges first."),
        "storage": ("The file could not be read or saved.",
                    "Check that the disk is available and that the file is not open in another program."),
        "other": ("The build stopped for a reason that has no plain explanation yet.",
                  "Send this report for a check. The technical details are at the bottom."),
    },
    "he": {
        "hole": ("יש בסריקה חור או כיס גדול מדי או לא סדיר, ואי אפשר לסגור אותו אוטומטית.",
                 "סרקו שוב את המקום המסומן, או פתחו את המודל וסגרו את החור עם כלי מילוי החורים."),
        "fragment": ("אחרי חיתוך החניכיים נשאר חלק שאינו מחובר לקשת. בדרך כלל זו שארית של הסורק, או שן שלא נסרקו "
                     "חניכיים סביבה.",
                     "מחקו את החלק המנותק עם הכלי להסרת חלקים מנותקים. אם זו שן אמיתית, סרקו שוב את החניכיים סביבה."),
        "fold": ("קו החניכיים מתקפל על עצמו, בדרך כלל כי נסרקו לחי, לשון או רקמה רפויה ליד השיניים.",
                 "מחקו את הרקמה המיותרת ליד המקום המסומן עם המברשת או הלאסו, ובנו שוב."),
        "cavity": ("לא ניתן היה ליצור חלל פנימי אחד ופתוח במודל החלול.",
                   "נסו דופן דקה יותר, מרווח חניכיים אחר או בסיס מלא."),
        "recognition": ("השיניים לא זוהו מספיק טוב כדי לקבוע את קו החיתוך.",
                        "ודאו שכל הקשת נסרקה ובנו שוב. אפשר גם לסמן שיניים ידנית."),
        "engraving": ("המודל נבנה, אבל לא ניתן היה לחרוט את השם בבטחה.",
                      "בחרו מקום אחר, כיתוב קטן יותר או אותיות בולטות."),
        "closed": ("המודל המוגמר לא היה סגור לגמרי, ולכן אינו בטוח להדפסה.",
                   "בנו שוב עם מרווח חניכיים אחר, או נקו קודם את שולי הסריקה."),
        "storage": ("לא ניתן היה לקרוא או לשמור את הקובץ.",
                    "ודאו שהכונן זמין ושהקובץ אינו פתוח בתוכנה אחרת."),
        "other": ("הבנייה נעצרה מסיבה שעדיין אין לה הסבר פשוט.",
                  "שלחו את הדוח לבדיקה. הפרטים הטכניים נמצאים בתחתית."),
    },
}

FAILURE_REPORT = {
    "en": {"saved": "Batch date", "what": "What happened", "tooth": "Nearest tooth", "attempts": "Attempts made",
           "picture": "The red ring marks the place, seen from above.", "no_picture": "No location was saved for this failure.",
           "todo": "What to do", "details": "Technical details"},
    "he": {"saved": "תאריך האצווה", "what": "מה קרה", "tooth": "השן הקרובה", "attempts": "מספר ניסיונות",
           "picture": "העיגול האדום מסמן את המקום, במבט מלמעלה.", "no_picture": "לא נשמר מיקום לכישלון הזה.",
           "todo": "מה לעשות", "details": "פרטים טכניים"},
}
