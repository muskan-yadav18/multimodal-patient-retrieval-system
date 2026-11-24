"""
Synthetic Multimodal Healthcare Dataset Generator.
Generates realistic medical records across 3 distinct modalities:
1. Handwritten Prescriptions (Rx slips with doctor header, medication, dosage, signature)
2. Scanned Lab Reports (Clinical pathology chemistry panels with reference ranges)
3. Diagnostic Images (Chest X-Rays, Renal Ultrasounds with anatomical features)
Aligned with MIMIC-CXR, IU Chest X-Ray, and ROCO datasets for academic validation.
"""

import os
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np
from src.config import SYNTHETIC_DATA_DIR

def draw_prescription_image(filepath: Path, patient_name: str, patient_id: str, date: str, 
                            doctor_name: str, clinic_name: str, medicines: list, advice: str):
    """Draws a realistic simulated handwritten medical prescription slip."""
    w, h = 750, 950
    # Warm off-white paper texture
    img = Image.new("RGB", (w, h), color=(253, 252, 248))
    draw = ImageDraw.Draw(img)

    # Doctor / Hospital Header
    draw.rectangle([(20, 20), (w - 20, 130)], outline=(30, 60, 120), width=2)
    draw.text((40, 30), clinic_name.upper(), fill=(20, 50, 110))
    draw.text((40, 55), f"Consultant: {doctor_name} (MBBS, MD)", fill=(40, 40, 40))
    draw.text((40, 75), "Department of Clinical Medicine | Reg No: MED-884920", fill=(70, 70, 70))
    draw.text((40, 95), "Contact: +91-11-26598000 | New Delhi, India", fill=(90, 90, 90))

    # Patient Meta Line
    draw.line([(20, 140), (w - 20, 140)], fill=(180, 180, 180), width=1)
    draw.text((40, 150), f"Patient ID: {patient_id}   Name: {patient_name}   Date: {date}", fill=(30, 30, 30))
    draw.line([(20, 175), (w - 20, 175)], fill=(180, 180, 180), width=1)

    # Medical Rx Symbol
    draw.text((45, 190), "Rx", fill=(20, 50, 110))
    draw.line([(45, 230), (120, 230)], fill=(20, 50, 110), width=2)

    # Prescription items (simulating handwritten ink appearance with slight jitter & dark blue ink)
    curr_y = 250
    for idx, med in enumerate(medicines, 1):
        # Simulated handwritten jitter
        jitter_x = 70 + (idx % 3) * 2
        draw.text((jitter_x, curr_y), f"{idx}. {med['name']} {med['dose']}", fill=(15, 30, 90))
        draw.text((jitter_x + 30, curr_y + 25), f"Sig: {med['instructions']}", fill=(20, 40, 110))
        curr_y += 65

    # Clinical Advice / Diagnosis Note
    curr_y += 30
    draw.text((50, curr_y), "Clinical Impressions & Advice:", fill=(50, 50, 50))
    curr_y += 25
    draw.text((70, curr_y), advice, fill=(20, 30, 80))

    # Doctor Signature at bottom right
    draw.line([(w - 240, h - 90), (w - 50, h - 90)], fill=(100, 100, 100), width=1)
    draw.text((w - 220, h - 130), f"Dr. {doctor_name.split()[-1]}", fill=(10, 20, 80))
    draw.text((w - 210, h - 80), "Authorized Signature", fill=(80, 80, 80))

    # Subtle paper aging / scan noise
    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))
    img.save(filepath, "PNG")

def draw_lab_report_image(filepath: Path, patient_name: str, patient_id: str, date: str,
                          lab_title: str, test_rows: list):
    """Draws a standardized structured laboratory pathology examination report."""
    w, h = 800, 1050
    img = Image.new("RGB", (w, h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Lab Banner
    draw.rectangle([(0, 0), (w, 80)], fill=(41, 128, 185))
    draw.text((40, 20), "APEX CLINICAL DIAGNOSTIC LABORATORIES", fill=(255, 255, 255))
    draw.text((40, 45), "NABL ACCREDITED CLINICAL PATHOLOGY & BIOCHEMISTRY", fill=(220, 240, 255))

    # Patient Details Box
    draw.rectangle([(30, 95), (w - 30, 180)], outline=(200, 200, 200), width=1)
    draw.text((50, 105), f"Patient Name: {patient_name}", fill=(0, 0, 0))
    draw.text((50, 125), f"Patient ID:   {patient_id}", fill=(0, 0, 0))
    draw.text((50, 145), f"Referred By:  Internal Medicine", fill=(0, 0, 0))

    draw.text((w - 320, 105), f"Collection Date: {date}", fill=(0, 0, 0))
    draw.text((w - 320, 125), f"Reporting Date:  {date}", fill=(0, 0, 0))
    draw.text((w - 320, 145), f"Sample Type:     Blood Serum / EDTA", fill=(0, 0, 0))

    # Test Panel Header
    draw.text((50, 200), lab_title.upper(), fill=(41, 128, 185))

    # Table Header
    y = 230
    draw.rectangle([(30, y), (w - 30, y + 30)], fill=(235, 240, 245))
    draw.text((45, y + 7), "Investigation / Parameter", fill=(40, 40, 40))
    draw.text((360, y + 7), "Observed Value", fill=(40, 40, 40))
    draw.text((520, y + 7), "Reference Range", fill=(40, 40, 40))
    draw.text((680, y + 7), "Units", fill=(40, 40, 40))

    y += 35
    for row in test_rows:
        param = row["param"]
        val = str(row["val"])
        ref = row["ref"]
        unit = row["unit"]
        status = row.get("status", "NORMAL")

        # Highlight abnormal values in bold red
        color = (200, 30, 30) if status != "NORMAL" else (30, 30, 30)
        flag = f" [{status}]" if status != "NORMAL" else ""

        draw.text((45, y + 5), param, fill=(30, 30, 30))
        draw.text((360, y + 5), f"{val}{flag}", fill=color)
        draw.text((520, y + 5), ref, fill=(80, 80, 80))
        draw.text((680, y + 5), unit, fill=(80, 80, 80))

        y += 28
        draw.line([(30, y), (w - 30, y)], fill=(230, 230, 230), width=1)
        y += 5

    # Footer Notes
    draw.text((40, h - 110), "Note: Tests performed on automated chemistry analyzer (Roche Cobas 6000).", fill=(100, 100, 100))
    draw.text((40, h - 90), "Clinical correlation is advised. For inquiries call customer care.", fill=(100, 100, 100))
    draw.line([(w - 240, h - 45), (w - 40, h - 45)], fill=(120, 120, 120), width=1)
    draw.text((w - 220, h - 35), "Dr. S. Nair, MD (Biochem)", fill=(50, 50, 50))

    img.save(filepath, "PNG")

def draw_diagnostic_scan_image(filepath: Path, scan_type: str, findings: str, patient_id: str, date: str):
    """Generates realistic synthetic clinical radiograph image (Chest X-Ray / Renal Ultrasound)."""
    w, h = 512, 512
    # Base radiograph grayscale background
    canvas = np.zeros((h, w), dtype=np.uint8)

    # Simulated thoracic / abdominal anatomy
    if "chest" in scan_type.lower() or "x-ray" in scan_type.lower():
        # Soft tissue outline
        for y in range(h):
            for x in range(w):
                # Rib cage ellipse
                dist_rib = ((x - 256) / 190)**2 + ((y - 256) / 210)**2
                if dist_rib < 1.0:
                    canvas[y, x] = int(35 + 25 * (1.0 - dist_rib))

        # Bilateral lung fields (radiolucent = darker)
        # Left lung
        for y in range(80, 420):
            for x in range(70, 220):
                d = ((x - 145) / 60)**2 + ((y - 250) / 140)**2
                if d < 1.0:
                    canvas[y, x] = int(18 + 15 * d)
        # Right lung
        for y in range(80, 420):
            for x in range(292, 442):
                d = ((x - 367) / 60)**2 + ((y - 250) / 140)**2
                if d < 1.0:
                    canvas[y, x] = int(18 + 15 * d)

        # Mediastinum and cardiac silhouette (radio-opaque = lighter)
        for y in range(120, 450):
            for x in range(210, 310):
                # Cardiac apex bias
                shift = int(35 * ((y - 200) / 250)) if y > 200 else 0
                if 200 - shift < x < 280:
                    canvas[y, x] = min(220, canvas[y, x] + 110)

        # Diaphragm domes
        for x in range(50, 460):
            dome_y = int(380 - 30 * np.sin((x - 50) / 410 * np.pi))
            if dome_y < h:
                canvas[dome_y:, x] = np.maximum(canvas[dome_y:, x], 140)

        # Add pneumonia infiltrate if indicated
        if "infiltrate" in findings.lower() or "consolidation" in findings.lower() or "pneumonia" in findings.lower():
            # Add dense patch in right lower lobe (bottom right lung field)
            for y in range(300, 390):
                for x in range(320, 420):
                    if ((x - 370)/45)**2 + ((y - 345)/40)**2 < 1.0:
                        canvas[y, x] = min(210, canvas[y, x] + int(85 + np.random.randint(-15, 15)))

    else:
        # Ultrasound texture (speckle noise + kidney renal bean outline)
        noise = np.random.normal(60, 25, (h, w)).clip(10, 240).astype(np.uint8)
        canvas = noise
        # Renal capsule oval
        for y in range(120, 390):
            for x in range(140, 370):
                d = ((x - 255) / 95)**2 + ((y - 255) / 120)**2
                if d < 1.0:
                    # Renal cortex echogenicity
                    canvas[y, x] = int(100 + 40 * (1.0 - d) + np.random.randint(-20, 20))
                if d < 0.35:
                    # Medullary pyramids / sinus
                    canvas[y, x] = int(160 + np.random.randint(-15, 15))

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    # Radiograph metadata annotation text (DICOM-style burned in text)
    draw.text((15, 15), f"PID: {patient_id}   DATE: {date}", fill=220)
    draw.text((15, 30), f"MODALITY: {scan_type.upper()}", fill=200)
    draw.text((w - 40, 20), "R", fill=240)
    draw.text((15, h - 30), f"IMPRESSION: {findings[:45]}...", fill=200)

    img.save(filepath, "PNG")

def generate_all_synthetic_patients():
    """Generates the full benchmark clinical cohort spanning 4 medical specialties."""
    cohort = [
        # 1. Nephrology Cohort
        {
            "patient_id": "PID-NEPH-101",
            "name": "Rajesh Kumar",
            "age": 58,
            "gender": "Male",
            "category": "nephrology",
            "records": [
                {
                    "type": "handwritten_prescription",
                    "filename": "PID-NEPH-101_prescription.png",
                    "date": "2026-10-15",
                    "doctor": "Dr. Amit Sharma",
                    "clinic": "Apollo Institute of Renal Sciences",
                    "medicines": [
                        {"name": "Furosemide", "dose": "40mg", "instructions": "1 tab OD morning before food"},
                        {"name": "Sodium Bicarbonate", "dose": "500mg", "instructions": "1 tab TDS after meals"},
                        {"name": "Calcium Acetate", "dose": "667mg", "instructions": "1 tab BD with meals"}
                    ],
                    "advice": "Strict low-potassium, low-sodium renal diet. Monitor 24-hr urine output and daily weight.",
                    "summary": "Prescription for Stage 4 Chronic Kidney Disease management with loop diuretic and phosphate binder."
                },
                {
                    "type": "scanned_lab_report",
                    "filename": "PID-NEPH-101_lab_report.png",
                    "date": "2026-10-14",
                    "lab_title": "Renal Function Panel & Serum Electrolytes",
                    "test_rows": [
                        {"param": "Serum Creatinine", "val": 2.85, "ref": "0.60 - 1.20", "unit": "mg/dL", "status": "HIGH"},
                        {"param": "Blood Urea Nitrogen", "val": 44.0, "ref": "7.0 - 20.0", "unit": "mg/dL", "status": "HIGH"},
                        {"param": "Estimated GFR (eGFR)", "val": 23.5, "ref": "90.0 - 120.0", "unit": "mL/min/1.73m2", "status": "LOW"},
                        {"param": "Serum Potassium", "val": 5.25, "ref": "3.50 - 5.00", "unit": "mEq/L", "status": "HIGH"},
                        {"param": "Serum Sodium", "val": 138.0, "ref": "135.0 - 145.0", "unit": "mEq/L", "status": "NORMAL"}
                    ],
                    "summary": "Elevated serum creatinine (2.85 mg/dL) and BUN (44 mg/dL) with reduced eGFR indicating advanced chronic renal impairment."
                },
                {
                    "type": "diagnostic_image",
                    "filename": "PID-NEPH-101_ultrasound.png",
                    "date": "2026-10-14",
                    "scan_type": "Renal B-Mode Ultrasound",
                    "findings": "Bilateral reduced kidney dimensions (Right: 8.2cm, Left: 8.0cm). Diffuse increased cortical echogenicity with loss of corticomedullary differentiation. No hydronephrosis or calculi.",
                    "summary": "Renal ultrasound demonstrating bilateral chronic parenchymal renal disease with cortical thinning."
                }
            ]
        },

        # 2. Pulmonology Cohort
        {
            "patient_id": "PID-PULM-102",
            "name": "Anita Patel",
            "age": 44,
            "gender": "Female",
            "category": "pulmonology",
            "records": [
                {
                    "type": "handwritten_prescription",
                    "filename": "PID-PULM-102_prescription.png",
                    "date": "2026-11-02",
                    "doctor": "Dr. Vikas Gupta",
                    "clinic": "Metro Chest and Respiratory Care",
                    "medicines": [
                        {"name": "Azithromycin", "dose": "500mg", "instructions": "1 tab OD x 5 days"},
                        {"name": "Amoxicillin-Clavulanate", "dose": "625mg", "instructions": "1 tab BD x 7 days"},
                        {"name": "Levosalbutamol Inhaler", "dose": "50mcg", "instructions": "2 puffs TID SOS"}
                    ],
                    "advice": "Deep breathing spirometry exercises. Steam inhalation twice daily. Repeat CXR in 3 weeks.",
                    "summary": "Prescription for community-acquired bacterial pneumonia treatment with dual antibiotic coverage."
                },
                {
                    "type": "scanned_lab_report",
                    "filename": "PID-PULM-102_lab_report.png",
                    "date": "2026-11-01",
                    "lab_title": "Complete Blood Count & Inflammatory Markers",
                    "test_rows": [
                        {"param": "White Blood Cells (WBC)", "val": 16.4, "ref": "4.0 - 11.0", "unit": "x10^3/uL", "status": "HIGH"},
                        {"param": "Neutrophils Percentage", "val": 84.5, "ref": "40.0 - 75.0", "unit": "%", "status": "HIGH"},
                        {"param": "Hemoglobin", "val": 12.8, "ref": "12.0 - 15.5", "unit": "g/dL", "status": "NORMAL"},
                        {"param": "Platelet Count", "val": 290.0, "ref": "150.0 - 450.0", "unit": "x10^3/uL", "status": "NORMAL"}
                    ],
                    "summary": "Leukocytosis with significant neutrophilic shift and elevated inflammatory reaction suggestive of acute bacterial infection."
                },
                {
                    "type": "diagnostic_image",
                    "filename": "PID-PULM-102_chest_xray.png",
                    "date": "2026-11-01",
                    "scan_type": "Chest Radiograph PA View (MIMIC-CXR Style)",
                    "findings": "Dense consolidation in the right lower lobe with visible air bronchograms. Costophrenic angles are clear. Normal cardiac silhouette. Impression: Right lower lobe acute lobar pneumonia.",
                    "summary": "Frontal chest radiograph demonstrating right lower lobe alveolar consolidation and dense infiltrates."
                }
            ]
        },

        # 3. Cardiology Cohort
        {
            "patient_id": "PID-CARD-103",
            "name": "Mohammad Irfan",
            "age": 62,
            "gender": "Male",
            "category": "cardiology",
            "records": [
                {
                    "type": "handwritten_prescription",
                    "filename": "PID-CARD-103_prescription.png",
                    "date": "2026-09-20",
                    "doctor": "Dr. Sunita Verma",
                    "clinic": "Fortis Escorts Heart Institute",
                    "medicines": [
                        {"name": "Atorvastatin", "dose": "40mg", "instructions": "1 tab HS at bedtime"},
                        {"name": "Lisinopril", "dose": "10mg", "instructions": "1 tab OD morning"},
                        {"name": "Aspirin", "dose": "75mg", "instructions": "1 tab OD after lunch"}
                    ],
                    "advice": "Strict cardiac low-fat diet. Daily 30 min brisk walk. Regular blood pressure logging morning and evening.",
                    "summary": "Cardiology regimen for coronary artery disease, dyslipidemia, and systemic hypertension control."
                },
                {
                    "type": "scanned_lab_report",
                    "filename": "PID-CARD-103_lab_report.png",
                    "date": "2026-09-19",
                    "lab_title": "Lipid Profile & Cardiac Biomarkers",
                    "test_rows": [
                        {"param": "Total Cholesterol", "val": 252.0, "ref": "125.0 - 200.0", "unit": "mg/dL", "status": "HIGH"},
                        {"param": "LDL Cholesterol", "val": 168.0, "ref": "< 100.0", "unit": "mg/dL", "status": "HIGH"},
                        {"param": "Triglycerides", "val": 218.0, "ref": "< 150.0", "unit": "mg/dL", "status": "HIGH"},
                        {"param": "Serum Potassium", "val": 4.30, "ref": "3.50 - 5.00", "unit": "mEq/L", "status": "NORMAL"}
                    ],
                    "summary": "Marked dyslipidemia with hypercholesterolemia and elevated atherogenic LDL levels."
                },
                {
                    "type": "diagnostic_image",
                    "filename": "PID-CARD-103_chest_xray.png",
                    "date": "2026-09-19",
                    "scan_type": "Chest Radiograph PA View (IU Chest X-Ray Style)",
                    "findings": "Marked cardiomegaly with cardiothoracic ratio measured at 0.58. Bilateral perihilar prominence consistent with mild pulmonary venous hypertension. Clear lung parenchyma.",
                    "summary": "PA chest radiograph showing cardiomegaly and mild pulmonary congestion."
                }
            ]
        },

        # 4. Endocrinology Cohort
        {
            "patient_id": "PID-ENDO-104",
            "name": "Sunita Rao",
            "age": 51,
            "gender": "Female",
            "category": "endocrinology",
            "records": [
                {
                    "type": "handwritten_prescription",
                    "filename": "PID-ENDO-104_prescription.png",
                    "date": "2026-10-28",
                    "doctor": "Dr. K. L. Roy",
                    "clinic": "Endocrine & Diabetes Care Center",
                    "medicines": [
                        {"name": "Metformin", "dose": "1000mg", "instructions": "1 tab BD immediately after meals"},
                        {"name": "Empagliflozin", "dose": "10mg", "instructions": "1 tab OD morning"},
                        {"name": "Amlodipine", "dose": "5mg", "instructions": "1 tab OD morning"}
                    ],
                    "advice": "Self-monitor fasting and post-prandial blood glucose twice weekly. Diabetic foot care compliance.",
                    "summary": "Prescription for uncontrolled Type 2 Diabetes Mellitus with SGLT2 inhibitor and biguanide therapy."
                },
                {
                    "type": "scanned_lab_report",
                    "filename": "PID-ENDO-104_lab_report.png",
                    "date": "2026-10-27",
                    "lab_title": "Comprehensive Glycemic Profile & Metabolic Chemistry",
                    "test_rows": [
                        {"param": "Fasting Blood Sugar", "val": 182.0, "ref": "70.0 - 99.0", "unit": "mg/dL", "status": "HIGH"},
                        {"param": "HbA1c (Glycated Hb)", "val": 8.85, "ref": "4.00 - 5.60", "unit": "%", "status": "HIGH"},
                        {"param": "Serum Creatinine", "val": 0.95, "ref": "0.60 - 1.20", "unit": "mg/dL", "status": "NORMAL"},
                        {"param": "Total Cholesterol", "val": 185.0, "ref": "125.0 - 200.0", "unit": "mg/dL", "status": "NORMAL"}
                    ],
                    "summary": "Severely elevated fasting glycemia and HbA1c demonstrating poor glycemic control in Type 2 Diabetes."
                },
                {
                    "type": "diagnostic_image",
                    "filename": "PID-ENDO-104_ultrasound.png",
                    "date": "2026-10-27",
                    "scan_type": "Abdominal Ultrasound (ROCO Style)",
                    "findings": "Diffuse increased hepatic parenchymal echogenicity with sound attenuation, diagnostic of Grade 1-2 hepatic steatosis (fatty liver). Normal pancreas, kidneys, and spleen.",
                    "summary": "Abdominal ultrasound revealing metabolic hepatic steatosis consistent with diabetic metabolic syndrome."
                }
            ]
        }
    ]

    manifest = []
    print(f"Generating synthetic multimodal medical cohort in: {SYNTHETIC_DATA_DIR}")

    for pat in cohort:
        pid = pat["patient_id"]
        pname = pat["name"]
        cat = pat["category"]

        for rec in pat["records"]:
            rtype = rec["type"]
            fname = rec["filename"]
            fpath = SYNTHETIC_DATA_DIR / fname
            txt_path = SYNTHETIC_DATA_DIR / fname.replace(".png", ".txt")
            date_str = rec["date"]
            summary_str = rec["summary"]

            if rtype == "handwritten_prescription":
                draw_prescription_image(
                    filepath=fpath,
                    patient_name=pname,
                    patient_id=pid,
                    date=date_str,
                    doctor_name=rec["doctor"],
                    clinic_name=rec["clinic"],
                    medicines=rec["medicines"],
                    advice=rec["advice"]
                )
                text_content = f"PRESCRIPTION - {rec['clinic']}\nDoctor: {rec['doctor']}\nPatient: {pname} (ID: {pid})\nDate: {date_str}\n"
                for med in rec["medicines"]:
                    text_content += f"- Rx: {med['name']} {med['dose']}, Sig: {med['instructions']}\n"
                text_content += f"Advice: {rec['advice']}\nSummary: {summary_str}"

            elif rtype == "scanned_lab_report":
                draw_lab_report_image(
                    filepath=fpath,
                    patient_name=pname,
                    patient_id=pid,
                    date=date_str,
                    lab_title=rec["lab_title"],
                    test_rows=rec["test_rows"]
                )
                text_content = f"LAB REPORT - {rec['lab_title']}\nPatient: {pname} (ID: {pid})\nDate: {date_str}\n"
                for row in rec["test_rows"]:
                    text_content += f"- {row['param']}: {row['val']} {row['unit']} (Ref: {row['ref']}) [{row.get('status', 'NORMAL')}]\n"
                text_content += f"Summary: {summary_str}"

            elif rtype == "diagnostic_image":
                draw_diagnostic_scan_image(
                    filepath=fpath,
                    scan_type=rec["scan_type"],
                    findings=rec["findings"],
                    patient_id=pid,
                    date=date_str
                )
                text_content = f"DIAGNOSTIC RADIOLOGY REPORT\nModality: {rec['scan_type']}\nPatient: {pname} (ID: {pid})\nDate: {date_str}\nFindings: {rec['findings']}\nSummary: {summary_str}"

            # Write text sidecar
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text_content)

            manifest_entry = {
                "record_id": fname.split(".")[0],
                "patient_id": pid,
                "patient_name": pname,
                "category": cat,
                "modality": rtype,
                "record_date": date_str,
                "file_path": str(fpath),
                "text_path": str(txt_path),
                "clinical_summary": summary_str,
                "extracted_text": text_content,
                "confidence_score": 0.94 if rtype != "handwritten_prescription" else 0.88
            }
            manifest.append(manifest_entry)

    # Save master manifest
    manifest_path = SYNTHETIC_DATA_DIR / "patient_cohort_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Successfully generated {len(manifest)} multimodal records across {len(cohort)} patient cohorts.")
    return manifest

if __name__ == "__main__":
    generate_all_synthetic_patients()
