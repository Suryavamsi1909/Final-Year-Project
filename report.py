import json
from pathlib import Path

from fpdf import FPDF

FOLDER = Path(__file__).parent
PEOPLE = json.loads((FOLDER / "ui" / "people.json").read_text())["people"]

INK = (11, 68, 64)
SOFT = (90, 125, 119)
DOT = (178, 208, 199)
RED = (214, 48, 38)

DISCLAIMER = (
    "This is a student project, not a medical diagnosis. "
    "If you have chest pain or trouble breathing, get emergency help now."
)


SOUTH_ASIAN_NOTE = (
    "People of South Asian descent often have a higher heart risk than the survey's Asian group "
    "as a whole, so this number may be too low for them."
)


def advice(high):
    if high:
        return "This tool calls that high risk. Please talk to a doctor about your heart health."
    return "This tool calls that low risk. If you have symptoms, see a doctor anyway."


def build_report(view):
    """Build the PDF in memory, so no one's health data is written to the server."""
    details, number = view["details"], view["number"]
    pdf = FPDF(format="A4")
    pdf.set_margin(20)
    pdf.set_auto_page_break(False)
    pdf.add_page()

    def text(x, y, width, content, size=11, style="", color=INK, height=None, align="L"):
        pdf.set_xy(x, y)
        pdf.set_font("Helvetica", style, size)
        pdf.set_text_color(*color)
        pdf.multi_cell(width, height or size * 0.48, content, align=align)
        return pdf.get_y()

    text(20, 16, 100, "CardioCare", 13, "B")
    text(110, 16, 80, "Heart risk report", 11, color=SOFT, align="R")

    # The same 1,000 people as on the page
    for i, (x, y, _) in enumerate(PEOPLE):
        pdf.set_fill_color(*(RED if i < number else DOT))
        pdf.circle(x=62 + x * 41, y=69 - y * 41, radius=0.8, style="F")

    y = text(114, 40, 76, f"{number} in 1,000 adults with your answers have heart disease.", 21, "B")
    y = text(114, y + 5, 76, f"The high-risk cut-off is {view['cutoff']}. The average in the survey "
             f"is {view['average']}. {advice(details['high'])}", 11, height=5.6)

    y = text(20, 117, 170, "Your answers, and how far each one moves the number", 14, "B") + 1
    y = text(20, y, 170, "Compared with leaving that answer blank. This shows how the estimate "
             "works, not what causes heart disease.", 9.5, color=SOFT) + 3
    biggest = max(abs(e["change"]) for e in details["effects"]) or 1
    for effect in details["effects"]:
        change = effect["change"]
        text(20, y, 42, effect["label"], 10)
        text(62, y, 55, effect["answer"], 10, color=SOFT)
        width = abs(change) / biggest * 28
        pdf.set_fill_color(*(RED if change > 0 else SOFT))
        if width:
            pdf.rect(147 if change > 0 else 147 - width, y + 0.6, width, 3.4, style="F")
        text(178, y, 12, f"{change:+d}" if change else "0", 10, align="R")
        y += 6.3

    y = text(20, y + 4, 170, "What each model estimated, per 1,000", 14, "B") + 2
    for model in details["models"]:
        text(20, y, 80, model["name"], 10)
        text(100, y, 20, str(model["number"]), 10, "B", align="R")
        y += 5.6

    note = details["note"] + " " if details["note"] else ""
    text(20, 268, 170, f"In testing, this tool caught {details['recall']}% of people with heart disease. "
         f"Of the people it called high risk, {details['precision']}% had it. The data covers US adults. "
         + note + DISCLAIMER, 9, color=SOFT, height=4.4)
    return bytes(pdf.output())
