import os, re
from pathlib import Path
from docx import Document
from docx.shared import Mm, Pt
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT

# Paths
base = Path(r"C:/Users/HP/.gemini/antigravity/scratch/multimodal_patient_retrieval/thesis")
md_path = base / "MASTER_THESIS_PHASE_1_REPORT.md"
output_path = base / "Phase_1_Project_Report.docx"

# Helper to add a heading with style
def add_heading(doc, text, level):
    doc.add_heading(text, level=level)

# Helper to add a paragraph with given style

def add_paragraph(doc, text, style=None, align=None):
    p = doc.add_paragraph(text)
    if style:
        p.style = style
    if align:
        p.alignment = align
    return p

# Initialize document
doc = Document()

# Set page margins (top 32mm, bottom 28mm, left 38mm, right 22mm)
section = doc.sections[0]
section.top_margin = Mm(32)
section.bottom_margin = Mm(28)
section.left_margin = Mm(38)
section.right_margin = Mm(22)

# Default font
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(12)

# Read markdown
if not md_path.exists():
    raise FileNotFoundError(f"Markdown source not found: {md_path}")

with md_path.open(encoding='utf-8') as f:
    lines = f.readlines()

# Simple parser: treat lines starting with '# ' as heading level 1, '## ' as level 2, etc.
for raw in lines:
    line = raw.rstrip('\n')
    if line.startswith('# '):
        add_heading(doc, line[2:], level=1)
    elif line.startswith('## '):
        add_heading(doc, line[3:], level=2)
    elif line.startswith('### '):
        add_heading(doc, line[4:], level=3)
    elif line.startswith('#### '):
        add_heading(doc, line[5:], level=4)
    elif line.strip() == '':
        doc.add_paragraph('')
    else:
        add_paragraph(doc, line)

# Save document
doc.save(output_path)
print(f"Generated {output_path}")
