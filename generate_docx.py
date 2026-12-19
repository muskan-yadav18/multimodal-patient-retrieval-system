import os
import sys
from docx import Document

# Path to the markdown source (artifact)
md_path = os.path.join(os.getenv('AGY_ARTIFACTS_DIR', ''), 'RESEARCH_PAPER.md')
# Fallback if env var not set – locate relative to script
if not os.path.isfile(md_path):
    # assume script is in same directory as markdown artifact
    md_path = os.path.abspath('RESEARCH_PAPER.md')

if not os.path.isfile(md_path):
    print('Markdown source not found:', md_path, file=sys.stderr)
    sys.exit(1)

with open(md_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

doc = Document()

# Simple conversion: treat headings starting with ## as heading level 2, # as title, etc.
for line in lines:
    stripped = line.strip('\n')
    if stripped.startswith('### '):
        doc.add_heading(stripped[4:], level=3)
    elif stripped.startswith('## '):
        doc.add_heading(stripped[3:], level=2)
    elif stripped.startswith('# '):
        doc.add_heading(stripped[2:], level=1)
    elif stripped.startswith('---'):
        # horizontal rule – ignore
        continue
    elif stripped == '':
        # blank line – add a paragraph break
        doc.add_paragraph('')
    else:
        doc.add_paragraph(stripped)

output_path = os.path.abspath('Multimodal_Patient_Retrieval_Research_Paper.docx')
doc.save(output_path)
print('DOCX written to', output_path)
