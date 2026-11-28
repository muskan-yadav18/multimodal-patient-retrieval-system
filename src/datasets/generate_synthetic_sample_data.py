"""
Synthetic Multimodal Healthcare Dataset Generator.
Generates realistic medical records across 3 distinct modalities:
1. Handwritten Prescriptions (Rx slips with doctor header, medication, dosage, signature)
2. Scanned Lab Reports (Clinical pathology chemistry panels with reference ranges)
3. Diagnostic Images (Chest X-Rays, Renal & Abdominal Ultrasounds with anatomical features)
Aligned with MIMIC-CXR, IU Chest X-Ray, and ROCO datasets for academic validation.
"""

import os
import json
import hashlib
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np
from src.config import SYNTHETIC_DATA_DIR


def _get_font(size: int = 16, bold: bool = False):
    """Loads readable TrueType font on Windows/Linux with Pillow fallback."""
    candidates = (
        [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\calibrib.ttf"]
        if bold
        else [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf"]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_prescription_image(
    filepath: Path,
    patient_name: str,
    patient_id: str,
    date: str,
    doctor_name: str,
    clinic_name: str,
    medicines: list,
    advice: str,
):
    """Draws a realistic simulated handwritten medical prescription slip."""
    w, h = 750, 950
    img = Image.new("RGB", (w, h), color=(253, 252, 248))
    draw = ImageDraw.Draw(img)

    font_header = _get_font(18, bold=True)
    font_sub = _get_font(14)
    font_rx = _get_font(26, bold=True)
    font_body = _get_font(16)
    font_small = _get_font(13)

    # Doctor / Hospital Header
    draw.rectangle([(20, 20), (w - 20, 132)], outline=(30, 60, 120), width=2)
    draw.text((40, 28), clinic_name.upper(), fill=(20, 50, 110), font=font_header)
    draw.text((40, 54), f"Consultant: {doctor_name} (MBBS, MD)", fill=(40, 40, 40), font=font_sub)
    draw.text((40, 76), "Department of Clinical Medicine | Reg No: MED-884920", fill=(70, 70, 70), font=font_small)
    draw.text((40, 98), "Contact: +91-11-26598000 | New Delhi, India", fill=(90, 90, 90), font=font_small)

    # Patient Meta Line
    draw.line([(20, 142), (w - 20, 142)], fill=(180, 180, 180), width=1)
    draw.text((40, 150), f"Patient ID: {patient_id}   Name: {patient_name}   Date: {date}", fill=(30, 30, 30), font=font_sub)
    draw.line([(20, 176), (w - 20, 176)], fill=(180, 180, 180), width=1)

    # Medical Rx Symbol
    draw.text((45, 190), "Rx", fill=(20, 50, 110), font=font_rx)
    draw.line([(45, 228), (120, 228)], fill=(20, 50, 110), width=2)

    # Prescription items
    curr_y = 250
    for idx, med in enumerate(medicines, 1):
        jitter_x = 70 + (idx % 3) * 2
        draw.text((jitter_x, curr_y), f"{idx}. {med['name']} {med['dose']}", fill=(15, 30, 90), font=font_body)
        draw.text((jitter_x + 28, curr_y + 26), f"Sig: {med['instructions']}", fill=(20, 40, 110), font=font_sub)
        curr_y += 68

    # Clinical Advice / Diagnosis Note
    curr_y += 30
    draw.text((50, curr_y), "Clinical Impressions & Advice:", fill=(50, 50, 50), font=font_sub)
    curr_y += 28
    # Wrap long advice lines nicely
    words = advice.split()
    line_buf = []
    for word in words:
        line_buf.append(word)
        if len(" ".join(line_buf)) > 58:
            draw.text((70, curr_y), " ".join(line_buf[:-1]), fill=(20, 30, 80), font=font_sub)
            curr_y += 22
            line_buf = [word]
    if line_buf:
        draw.text((70, curr_y), " ".join(line_buf), fill=(20, 30, 80), font=font_sub)

    # Doctor Signature at bottom right
    draw.line([(w - 240, h - 90), (w - 50, h - 90)], fill=(100, 100, 100), width=1)
    draw.text((w - 220, h - 124), f"Dr. {doctor_name.split()[-1]}", fill=(10, 20, 80), font=font_body)
    draw.text((w - 210, h - 78), "Authorized Signature", fill=(80, 80, 80), font=font_small)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.35))
    img.save(filepath, "PNG")


def draw_lab_report_image(
    filepath: Path,
    patient_name: str,
    patient_id: str,
    date: str,
    lab_title: str,
    test_rows: list,
):
    """Draws a standardized structured laboratory pathology examination report."""
    w, h = 840, 1050
    img = Image.new("RGB", (w, h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_banner = _get_font(18, bold=True)
    font_sub = _get_font(14)
    font_title = _get_font(16, bold=True)
    font_row = _get_font(14)
    font_small = _get_font(12)

    # Lab Banner
    draw.rectangle([(0, 0), (w, 82)], fill=(41, 128, 185))
    draw.text((40, 18), "APEX CLINICAL DIAGNOSTIC LABORATORIES", fill=(255, 255, 255), font=font_banner)
    draw.text((40, 46), "NABL ACCREDITED CLINICAL PATHOLOGY & BIOCHEMISTRY", fill=(220, 240, 255), font=font_sub)

    # Patient Details Box
    draw.rectangle([(30, 96), (w - 30, 182)], outline=(200, 200, 200), width=1)
    draw.text((50, 106), f"Patient Name: {patient_name}", fill=(0, 0, 0), font=font_row)
    draw.text((50, 128), f"Patient ID:   {patient_id}", fill=(0, 0, 0), font=font_row)
    draw.text((50, 150), "Referred By:  Internal Medicine", fill=(0, 0, 0), font=font_row)

    draw.text((w - 330, 106), f"Collection Date: {date}", fill=(0, 0, 0), font=font_row)
    draw.text((w - 330, 128), f"Reporting Date:  {date}", fill=(0, 0, 0), font=font_row)
    draw.text((w - 330, 150), "Sample Type:     Blood Serum / EDTA", fill=(0, 0, 0), font=font_row)

    # Test Panel Header
    draw.text((45, 200), lab_title.upper(), fill=(41, 128, 185), font=font_title)

    # Table Header
    y = 232
    draw.rectangle([(30, y), (w - 30, y + 32)], fill=(235, 240, 245))
    draw.text((45, y + 8), "Investigation / Parameter", fill=(40, 40, 40), font=font_row)
    draw.text((370, y + 8), "Observed Value", fill=(40, 40, 40), font=font_row)
    draw.text((535, y + 8), "Reference Range", fill=(40, 40, 40), font=font_row)
    draw.text((695, y + 8), "Units", fill=(40, 40, 40), font=font_row)

    y += 38
    for row in test_rows:
        param = row["param"]
        val = str(row["val"])
        ref = row["ref"]
        unit = row["unit"]
        status = row.get("status", "NORMAL")

        color = (200, 30, 30) if status != "NORMAL" else (30, 30, 30)
        flag = f" [{status}]" if status != "NORMAL" else ""

        draw.text((45, y + 6), param, fill=(30, 30, 30), font=font_row)
        draw.text((370, y + 6), f"{val}{flag}", fill=color, font=font_row)
        draw.text((535, y + 6), ref, fill=(80, 80, 80), font=font_row)
        draw.text((695, y + 6), unit, fill=(80, 80, 80), font=font_row)

        y += 32
        draw.line([(30, y), (w - 30, y)], fill=(230, 230, 230), width=1)
        y += 6

    # Footer Notes
    draw.text((40, h - 110), "Note: Tests performed on automated chemistry analyzer (Roche Cobas 6000).", fill=(100, 100, 100), font=font_small)
    draw.text((40, h - 88), "Clinical correlation is advised. For inquiries call customer care.", fill=(100, 100, 100), font=font_small)
    draw.line([(w - 240, h - 48), (w - 40, h - 48)], fill=(120, 120, 120), width=1)
    draw.text((w - 225, h - 38), "Dr. S. Nair, MD (Biochem)", fill=(50, 50, 50), font=font_small)

    img.save(filepath, "PNG")


def draw_diagnostic_scan_image(filepath: Path, scan_type: str, findings: str, patient_id: str, date: str):
    """Generates deterministic synthetic clinical radiograph image (Chest X-Ray / Ultrasound) using vectorized NumPy."""
    w, h = 512, 512
    seed = int(hashlib.md5(f"{patient_id}_{scan_type}_{date}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    canvas = np.zeros((h, w), dtype=np.float32)

    if "chest" in scan_type.lower() or "x-ray" in scan_type.lower():
        dist_rib = ((xx - 256.0) / 190.0) ** 2 + ((yy - 256.0) / 210.0) ** 2
        rib_mask = dist_rib < 1.0
        canvas[rib_mask] = 35.0 + 25.0 * (1.0 - dist_rib[rib_mask])

        # Bilateral lung fields (radiolucent)
        d_left = ((xx - 145.0) / 60.0) ** 2 + ((yy - 250.0) / 140.0) ** 2
        left_mask = (xx >= 70) & (xx < 220) & (yy >= 80) & (yy < 420) & (d_left < 1.0)
        canvas[left_mask] = 18.0 + 15.0 * d_left[left_mask]

        d_right = ((xx - 367.0) / 60.0) ** 2 + ((yy - 250.0) / 140.0) ** 2
        right_mask = (xx >= 292) & (xx < 442) & (yy >= 80) & (yy < 420) & (d_right < 1.0)
        canvas[right_mask] = 18.0 + 15.0 * d_right[right_mask]

        # Mediastinum and cardiac silhouette
        cardio_scale = 1.25 if "cardiomegaly" in findings.lower() else 1.0
        shift = np.where(yy > 200.0, 35.0 * cardio_scale * ((yy - 200.0) / 250.0), 0.0)
        heart_mask = (yy >= 120) & (yy < 450) & (xx >= 200.0 - shift) & (xx < 280.0)
        canvas[heart_mask] = np.minimum(220.0, canvas[heart_mask] + 110.0)

        # Diaphragm domes
        dome_x = np.clip(xx, 50.0, 460.0)
        dome_y = 380.0 - 30.0 * np.sin((dome_x - 50.0) / 410.0 * np.pi)
        diaphragm_mask = (xx >= 50) & (xx < 460) & (yy >= dome_y)
        canvas[diaphragm_mask] = np.maximum(canvas[diaphragm_mask], 140.0)

        # Pneumonia infiltrate if indicated
        if any(k in findings.lower() for k in ("infiltrate", "consolidation", "pneumonia")):
            d_inf = ((xx - 370.0) / 45.0) ** 2 + ((yy - 345.0) / 40.0) ** 2
            inf_mask = (yy >= 300) & (yy < 390) & (xx >= 320) & (xx < 420) & (d_inf < 1.0)
            inf_noise = rng.integers(-15, 16, size=(h, w)).astype(np.float32)
            canvas[inf_mask] = np.minimum(210.0, canvas[inf_mask] + 85.0 + inf_noise[inf_mask])
    else:
        # Ultrasound speckle & anatomical organ contour
        canvas = rng.normal(60.0, 25.0, size=(h, w)).clip(10.0, 240.0).astype(np.float32)
        d = ((xx - 255.0) / 95.0) ** 2 + ((yy - 255.0) / 120.0) ** 2
        outer_mask = (yy >= 120) & (yy < 390) & (xx >= 140) & (xx < 370) & (d < 1.0)
        cortex_noise = rng.integers(-20, 21, size=(h, w)).astype(np.float32)
        canvas[outer_mask] = 100.0 + 40.0 * (1.0 - d[outer_mask]) + cortex_noise[outer_mask]
        inner_mask = (yy >= 120) & (yy < 390) & (xx >= 140) & (xx < 370) & (d < 0.35)
        sinus_noise = rng.integers(-15, 16, size=(h, w)).astype(np.float32)
        canvas[inner_mask] = 160.0 + sinus_noise[inner_mask]

    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(img)
    font_anno = _get_font(13)
    draw.text((15, 15), f"PID: {patient_id}   DATE: {date}", fill=225, font=font_anno)
    draw.text((15, 34), f"MODALITY: {scan_type.upper()}", fill=205, font=font_anno)
    draw.text((w - 35, 18), "R", fill=240, font=font_anno)
    draw.text((15, h - 32), f"IMPRESSION: {findings[:48]}...", fill=205, font=font_anno)

    img.save(filepath, "PNG")


def generate_all_synthetic_patients():
    """Generates the full benchmark clinical cohort spanning 4 medical specialties."""
    cohort = [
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
                        {"name": "Calcium Acetate", "dose": "667mg", "instructions": "1 tab BD with meals"},
                    ],
                    "advice": "Strict low-potassium, low-sodium renal diet. Monitor 24-hr urine output and daily weight.",
                    "summary": "Prescription for Stage 4 Chronic Kidney Disease management with loop diuretic and phosphate binder.",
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
                        {"param": "Serum Sodium", "val": 138.0, "ref": "135.0 - 145.0", "unit": "mEq/L", "status": "NORMAL"},
                    ],
                    "summary": "Elevated serum creatinine (2.85 mg/dL) and BUN (44 mg/dL) with reduced eGFR indicating advanced chronic renal impairment.",
                },
                {
                    "type": "diagnostic_image",
                    "filename": "PID-NEPH-101_ultrasound.png",
                    "date": "2026-10-14",
                    "scan_type": "Renal B-Mode Ultrasound",
                    "findings": "Bilateral reduced kidney dimensions (Right: 8.2cm, Left: 8.0cm). Diffuse increased cortical echogenicity with loss of corticomedullary differentiation. No hydronephrosis or calculi.",
                    "summary": "Renal ultrasound demonstrating bilateral chronic parenchymal renal disease with cortical thinning.",
                },
            ],
        },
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
                        {"name": "Levosalbutamol Inhaler", "dose": "50mcg", "instructions": "2 puffs TID SOS"},
                    ],
                    "advice": "Deep breathing spirometry exercises. Steam inhalation twice daily. Repeat CXR in 3 weeks.",
                    "summary": "Prescription for community-acquired bacterial pneumonia treatment with dual antibiotic coverage.",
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
                        {"param": "Platelet Count", "val": 290.0, "ref": "150.0 - 450.0", "unit": "x10^3/uL", "status": "NORMAL"},
                    ],
                    "summary": "Leukocytosis with significant neutrophilic shift and elevated inflammatory reaction suggestive of acute bacterial infection.",
                },
                {
                    "type": "diagnostic_image",
                    "filename": "PID-PULM-102_chest_xray.png",
                    "date": "2026-11-01",
                    "scan_type": "Chest Radiograph PA View (MIMIC-CXR Style)",
                    "findings": "Dense consolidation in the right lower lobe with visible air bronchograms. Costophrenic angles are clear. Normal cardiac silhouette. Impression: Right lower lobe acute lobar pneumonia.",
                    "summary": "Frontal chest radiograph demonstrating right lower lobe alveolar consolidation and dense infiltrates.",
                },
            ],
        },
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
                        {"name": "Aspirin", "dose": "75mg", "instructions": "1 tab OD after lunch"},
                    ],
                    "advice": "Strict cardiac low-fat diet. Daily 30 min brisk walk. Regular blood pressure logging morning and evening.",
                    "summary": "Cardiology regimen for coronary artery disease, dyslipidemia, and systemic hypertension control.",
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
                        {"param": "Serum Potassium", "val": 4.30, "ref": "3.50 - 5.00", "unit": "mEq/L", "status": "NORMAL"},
                    ],
                    "summary": "Marked dyslipidemia with hypercholesterolemia and elevated atherogenic LDL levels.",
                },
                {
                    "type": "diagnostic_image",
                    "filename": "PID-CARD-103_chest_xray.png",
                    "date": "2026-09-19",
                    "scan_type": "Chest Radiograph PA View (IU Chest X-Ray Style)",
                    "findings": "Marked cardiomegaly with cardiothoracic ratio measured at 0.58. Bilateral perihilar prominence consistent with mild pulmonary venous hypertension. Clear lung parenchyma.",
                    "summary": "PA chest radiograph showing cardiomegaly and mild pulmonary congestion.",
                },
            ],
        },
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
                        {"name": "Amlodipine", "dose": "5mg", "instructions": "1 tab OD morning"},
                    ],
                    "advice": "Self-monitor fasting and post-prandial blood glucose twice weekly. Diabetic foot care compliance.",
                    "summary": "Prescription for uncontrolled Type 2 Diabetes Mellitus with SGLT2 inhibitor and biguanide therapy.",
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
                        {"param": "Total Cholesterol", "val": 185.0, "ref": "125.0 - 200.0", "unit": "mg/dL", "status": "NORMAL"},
                    ],
                    "summary": "Severely elevated fasting glycemia and HbA1c demonstrating poor glycemic control in Type 2 Diabetes.",
                },
                {
                    "type": "diagnostic_image",
                    "filename": "PID-ENDO-104_ultrasound.png",
                    "date": "2026-10-27",
                    "scan_type": "Abdominal Ultrasound (ROCO Style)",
                    "findings": "Diffuse increased hepatic parenchymal echogenicity with sound attenuation, diagnostic of Grade 1-2 hepatic steatosis (fatty liver). Normal pancreas, kidneys, and spleen.",
                    "summary": "Abdominal ultrasound revealing metabolic hepatic steatosis consistent with diabetic metabolic syndrome.",
                },
            ],
        },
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
            text_content = ""

            if rtype == "handwritten_prescription":
                draw_prescription_image(
                    filepath=fpath,
                    patient_name=pname,
                    patient_id=pid,
                    date=date_str,
                    doctor_name=rec["doctor"],
                    clinic_name=rec["clinic"],
                    medicines=rec["medicines"],
                    advice=rec["advice"],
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
                    test_rows=rec["test_rows"],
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
                    date=date_str,
                )
                text_content = f"DIAGNOSTIC RADIOLOGY REPORT\nModality: {rec['scan_type']}\nPatient: {pname} (ID: {pid})\nDate: {date_str}\nFindings: {rec['findings']}\nSummary: {summary_str}"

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
                "confidence_score": 0.94 if rtype != "handwritten_prescription" else 0.88,
            }
            manifest.append(manifest_entry)

    manifest_path = SYNTHETIC_DATA_DIR / "patient_cohort_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Successfully generated {len(manifest)} multimodal records across {len(cohort)} patient cohorts.")
    return manifest


if __name__ == "__main__":
    generate_all_synthetic_patients()
