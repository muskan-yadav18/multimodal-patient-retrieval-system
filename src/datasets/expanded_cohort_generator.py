"""
Expanded Multimodal Benchmark Cohort Generator (192 Patients / 576 Records).

Generates a reproducible patient-disjoint Train / Validation / Test benchmark across
12 clinical specialties and 48 distinct clinical phenotypes (4 patients/phenotype):
  - Train split: 96 patients (288 records) for cross-modal alignment & vocab fitting
  - Val split:   48 patients (144 records) + 72 validation queries for tuning
  - Test split:  48 patients (144 records) + 144 held-out evaluation queries (x 5 seeds = 720 runs)

Includes realistic visual degradations (skew, Gaussian blur/noise, ink fading),
five hospital lab-report layouts, multi-variant query phrasings, calibrated OCR
character-confusion noise tied to confidence scores, and morphologically distinct
CXR, CT/MRI, MSK radiograph, and B-Mode ultrasound images.
"""

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.config import DATA_DIR

BENCHMARK_COHORT_DIR = DATA_DIR / "benchmark_cohort"


def _get_font(size: int = 15, bold: bool = False, italic: bool = False):
    candidates = []
    if bold and italic:
        candidates = [r"C:\Windows\Fonts\timesbi.ttf", r"C:\Windows\Fonts\arialbi.ttf"]
    elif bold:
        candidates = [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\timesbd.ttf"]
    elif italic:
        candidates = [r"C:\Windows\Fonts\segoepr.ttf", r"C:\Windows\Fonts\timesi.ttf", r"C:\Windows\Fonts\ariali.ttf"]
    else:
        candidates = [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\times.ttf"]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# 24 distinct clinical phenotypes across 6 specialties (4 per specialty)
CLINICAL_PHENOTYPES: List[Dict[str, Any]] = [
    # ---- NEPHROLOGY (4) ----
    {
        "phenotype_id": "neph_ckd4",
        "category": "nephrology",
        "condition": "Stage 4 Chronic Kidney Disease",
        "rx_drugs": [("Furosemide", "40mg", "1 tab OD morning before food"), ("Sodium Bicarbonate", "500mg", "1 tab TDS after meals"), ("Calcium Acetate", "667mg", "1 tab BD with meals")],
        "rx_advice": "Low-potassium, low-sodium renal diet; daily urine output charting.",
        "lab_panel": "Renal Function & Electrolytes",
        "lab_values": [("Serum Creatinine", 2.95, "0.60-1.20", "mg/dL", "HIGH"), ("Blood Urea Nitrogen (BUN)", 46.0, "7.0-20.0", "mg/dL", "HIGH"), ("Estimated GFR (eGFR)", 22.4, "90.0-120.0", "mL/min/1.73m2", "LOW"), ("Serum Potassium", 5.3, "3.5-5.0", "mEq/L", "HIGH")],
        "img_modality": "Renal B-Mode Ultrasound",
        "img_style": "us_ckd_shrunken",
        "img_finding": "Bilateral shrunken kidneys (8.0 cm) with diffuse increased cortical echogenicity and parenchymal thinning; no hydronephrosis.",
        "tri_paraphrase": "progressive renal insufficiency with elevated creatinine low filtration rate loop diuretic and cortical thinning ultrasound",
        "dual_paraphrase": "bicarbonate phosphate binder therapy alongside hyperkalemia and elevated blood urea nitrogen",
        "noisy_query": "creatinne furosmide renal parenchymal thining egfr",
    },
    {
        "phenotype_id": "neph_aki",
        "category": "nephrology",
        "condition": "Acute Kidney Injury with Fluid Overload",
        "rx_drugs": [("Torsemide", "20mg", "1 tab BD IV/oral"), ("Metolazone", "2.5mg", "1 tab OD morning"), ("Sevelamer", "800mg", "1 tab TDS with meals")],
        "rx_advice": "Strict fluid restriction 1L/day; withhold nephrotoxic NSAIDs.",
        "lab_panel": "Acute Renal Injury Panel",
        "lab_values": [("Serum Creatinine", 3.85, "0.60-1.20", "mg/dL", "HIGH"), ("Blood Urea Nitrogen (BUN)", 62.0, "7.0-20.0", "mg/dL", "HIGH"), ("Estimated GFR (eGFR)", 16.5, "90.0-120.0", "mL/min/1.73m2", "LOW"), ("Serum Sodium", 129.0, "135.0-145.0", "mEq/L", "LOW")],
        "img_modality": "Renal B-Mode Ultrasound",
        "img_style": "us_aki_enlarged",
        "img_finding": "Bilateral enlarged edematous renal parenchyma (12.8 cm) with hypoechoic medullary pyramids and preserved corticomedullary rim.",
        "tri_paraphrase": "acute azotemia hyponatremia torsemide diuretic regimen and enlarged edematous kidney ultrasound",
        "dual_paraphrase": "metolazone sevelamer prescription with severe serum creatinine spike above 3.5",
        "noisy_query": "torsemde acute kidney edematous renal bun 62",
    },
    {
        "phenotype_id": "neph_stone",
        "category": "nephrology",
        "condition": "Obstructive Nephrolithiasis with Hydronephrosis",
        "rx_drugs": [("Tamsulosin", "0.4mg", "1 cap HS bedtime"), ("Potassium Citrate", "1080mg", "1 tab BD after food"), ("Drotaverine", "80mg", "1 tab SOS flank pain")],
        "rx_advice": "Oral hydration 2.5L/day unless obstructed; strain urine for calculus.",
        "lab_panel": "Urinary & Renal Calculus Profile",
        "lab_values": [("Serum Creatinine", 1.75, "0.60-1.20", "mg/dL", "HIGH"), ("Uric Acid", 8.6, "3.5-7.2", "mg/dL", "HIGH"), ("Estimated GFR (eGFR)", 44.0, "90.0-120.0", "mL/min/1.73m2", "LOW")],
        "img_modality": "Renal & KUB Ultrasound",
        "img_style": "us_hydronephrosis",
        "img_finding": "Moderate right hydronephrosis with dilated anechoic pelvicalyceal system and 9 mm echogenic obstructing calculus casting posterior acoustic shadow.",
        "tri_paraphrase": "obstructive kidney stone colic tamsulosin alpha blocker hyperuricemia and pelvicalyceal hydronephrosis ultrasound",
        "dual_paraphrase": "potassium citrate tamsulosin dosing with elevated serum creatinine and hyperuricemia 8.6",
        "noisy_query": "tamsulsin hydroneprosis renal calculi uric acid",
    },
    {
        "phenotype_id": "neph_diab",
        "category": "nephrology",
        "condition": "Diabetic Nephropathy with Proteinuria",
        "rx_drugs": [("Telmisartan", "40mg", "1 tab OD morning"), ("Dapagliflozin", "10mg", "1 tab OD morning"), ("Finerenone", "10mg", "1 tab OD")],
        "rx_advice": "Monitor blood pressure daily; avoid high-protein supplementation.",
        "lab_panel": "Diabetic Renal Microvascular Panel",
        "lab_values": [("Serum Creatinine", 1.92, "0.60-1.20", "mg/dL", "HIGH"), ("Estimated GFR (eGFR)", 37.5, "90.0-120.0", "mL/min/1.73m2", "LOW"), ("HbA1c", 7.9, "4.0-5.6", "%", "HIGH")],
        "img_modality": "Renal Doppler & B-Mode US",
        "img_style": "us_diab_neph",
        "img_finding": "Normal-to-mildly reduced renal length (9.4 cm) with mildly increased cortical reflectivity and preserved corticomedullary boundary.",
        "tri_paraphrase": "diabetic kidney disease sglt2 inhibitor telmisartan blockade reduced egfr and mild cortical reflectivity scan",
        "dual_paraphrase": "dapagliflozin finerenone regimen for proteinuric kidney impairment with elevated hba1c",
        "noisy_query": "telmisartn dapagliflozn diabetic nephropathy egfr",
    },
    # ---- PULMONOLOGY (4) ----
    {
        "phenotype_id": "pulm_pneum",
        "category": "pulmonology",
        "condition": "Community-Acquired Lower Lobe Pneumonia",
        "rx_drugs": [("Azithromycin", "500mg", "1 tab OD x 5 days"), ("Amoxicillin-Clavulanate", "625mg", "1 tab BD x 7 days"), ("Levosalbutamol", "100mcg", "2 puffs SOS")],
        "rx_advice": "Complete full antibiotic course; steam inhalation and temperature chart.",
        "lab_panel": "CBC & Inflammatory Infection Panel",
        "lab_values": [("White Blood Cell Count (WBC)", 17.4, "4.0-11.0", "10^3/uL", "HIGH"), ("Neutrophils", 84.0, "40.0-70.0", "%", "HIGH"), ("Hemoglobin", 12.2, "13.0-17.0", "g/dL", "LOW")],
        "img_modality": "Chest X-Ray PA View",
        "img_style": "cxr_pneumonia_rll",
        "img_finding": "Focal right lower-lobe airspace consolidation with air bronchograms and patchy alveolar infiltrate; cardiac contour normal.",
        "tri_paraphrase": "bacterial lung infection neutrophilic leukocytosis macrolide beta-lactam antibiotics and lower lobe chest consolidation",
        "dual_paraphrase": "azithromycin amoxicillin clavulanate therapy with elevated white blood cell count",
        "noisy_query": "azithromcin pneumona wbc leukocytoss rll infiltrate",
    },
    {
        "phenotype_id": "pulm_copd",
        "category": "pulmonology",
        "condition": "Acute COPD Exacerbation with Hyperinflation",
        "rx_drugs": [("Tiotropium", "18mcg", "1 puff OD inhaler"), ("Budesonide-Formoterol", "200mcg", "2 puffs BD"), ("Prednisolone", "30mg", "1 tab OD x 5 days")],
        "rx_advice": "Strict smoking cessation; check inhaler spacer technique.",
        "lab_panel": "Respiratory Hematology & Metabolic Panel",
        "lab_values": [("White Blood Cell Count (WBC)", 11.8, "4.0-11.0", "10^3/uL", "HIGH"), ("Hemoglobin", 16.4, "13.0-17.0", "g/dL", "NORMAL"), ("Fasting Glucose", 132.0, "70.0-99.0", "mg/dL", "HIGH")],
        "img_modality": "Chest X-Ray PA View",
        "img_style": "cxr_copd_hyper",
        "img_finding": "Bilateral lung hyperinflation with hyperlucent emphysematous fields, widened intercostal spaces, and flattened hemidiaphragms.",
        "tri_paraphrase": "obstructive airway flare tiotropium bronchodilator steroid burst mild steroid hyperglycemia and hyperinflated lungs radiograph",
        "dual_paraphrase": "tiotropium budesonide formoterol inhaler prednisolone burst with mild steroid hyperglycemia",
        "noisy_query": "tiotropum copd hyperinflatd lung prednisolon",
    },
    {
        "phenotype_id": "pulm_effusion",
        "category": "pulmonology",
        "condition": "Parapneumonic Pleural Effusion",
        "rx_drugs": [("Levofloxacin", "750mg", "1 tab OD x 7 days"), ("Furosemide", "20mg", "1 tab OD"), ("Acetylcysteine", "600mg", "1 tab BD")],
        "rx_advice": "Follow-up chest radiograph in 7 days; report worsening dyspnea.",
        "lab_panel": "Infection & Pleural Workup Panel",
        "lab_values": [("White Blood Cell Count (WBC)", 14.2, "4.0-11.0", "10^3/uL", "HIGH"), ("Platelets", 412.0, "150.0-400.0", "10^3/uL", "HIGH"), ("Hemoglobin", 11.4, "13.0-17.0", "g/dL", "LOW")],
        "img_modality": "Chest X-Ray PA View",
        "img_style": "cxr_effusion",
        "img_finding": "Dense homogeneous left basal opacity with meniscus sign blunting the left costophrenic angle consistent with pleural fluid.",
        "tri_paraphrase": "fluoroquinolone respiratory therapy reactive thrombocytosis leukocytosis and blunted costophrenic pleural effusion meniscus",
        "dual_paraphrase": "levofloxacin acetylcysteine prescription with elevated wbc 14.2 reactive thrombocytosis and anemia",
        "noisy_query": "levofloxacn pleural efusion meniscus costophrenic",
    },
    {
        "phenotype_id": "pulm_bronch",
        "category": "pulmonology",
        "condition": "Acute Bronchitis with Airway Inflammation",
        "rx_drugs": [("Doxycycline", "100mg", "1 cap BD x 5 days"), ("Salbutamol", "2mg", "1 tab BD"), ("Montelukast", "10mg", "1 tab HS")],
        "rx_advice": "Avoid cold allergens and dust; warm hydration.",
        "lab_panel": "Basic Respiratory Blood Count",
        "lab_values": [("White Blood Cell Count (WBC)", 11.3, "4.0-11.0", "10^3/uL", "HIGH"), ("Neutrophils", 73.5, "40.0-70.0", "%", "HIGH"), ("Hemoglobin", 13.8, "13.0-17.0", "g/dL", "NORMAL")],
        "img_modality": "Chest X-Ray PA View",
        "img_style": "cxr_bronchitis",
        "img_finding": "Bilateral perihilar peribronchial cuffing and mild interstitial markings without focal lobar consolidation or effusion.",
        "tri_paraphrase": "airway bronchitis doxycycline montelukast therapy mild neutrophilia and peribronchial chest cuffing",
        "dual_paraphrase": "doxycycline salbutamol montelukast prescription with neutrophilia 73.5 and borderline wbc elevation",
        "noisy_query": "doxycyclne bronchits peribronchl cuffing",
    },
    # ---- CARDIOLOGY (4) ----
    {
        "phenotype_id": "card_hf",
        "category": "cardiology",
        "condition": "Congestive Heart Failure with Cardiomegaly",
        "rx_drugs": [("Carvedilol", "6.25mg", "1 tab BD"), ("Lisinopril", "10mg", "1 tab OD"), ("Spironolactone", "25mg", "1 tab OD morning")],
        "rx_advice": "Daily weight monitoring; sodium intake below 2g/day.",
        "lab_panel": "Cardiac Risk & Lipid Panel",
        "lab_values": [("Total Cholesterol", 242.0, "120.0-200.0", "mg/dL", "HIGH"), ("LDL Cholesterol", 158.0, "0.0-100.0", "mg/dL", "HIGH"), ("Serum Creatinine", 1.38, "0.60-1.20", "mg/dL", "HIGH")],
        "img_modality": "Chest X-Ray PA View",
        "img_style": "cxr_cardiomegaly",
        "img_finding": "Marked cardiomegaly (cardiothoracic ratio 0.62) with cephalization of upper-lobe pulmonary vessels and mild Kerley B lines.",
        "tri_paraphrase": "dilated heart failure beta blocker ace inhibitor therapy dyslipidemia and enlarged cardiothoracic silhouette radiograph",
        "dual_paraphrase": "carvedilol lisinopril spironolactone prescription with ldl cholesterol 158 and mild creatinine rise",
        "noisy_query": "carvedill cardiomegali lisinoprl ldl 158",
    },
    {
        "phenotype_id": "card_dyslip",
        "category": "cardiology",
        "condition": "Hypertensive Dyslipidemia & Coronary Risk",
        "rx_drugs": [("Rosuvastatin", "20mg", "1 tab HS bedtime"), ("Amlodipine", "5mg", "1 tab OD morning"), ("Ezetimibe", "10mg", "1 tab OD")],
        "rx_advice": "Brisk aerobic walking 30 min daily; avoid trans fats.",
        "lab_panel": "Comprehensive Lipid Profile",
        "lab_values": [("Total Cholesterol", 282.0, "120.0-200.0", "mg/dL", "HIGH"), ("LDL Cholesterol", 194.0, "0.0-100.0", "mg/dL", "HIGH"), ("Triglycerides", 268.0, "0.0-150.0", "mg/dL", "HIGH")],
        "img_modality": "Chest X-Ray PA View",
        "img_style": "cxr_normal_aorta",
        "img_finding": "Borderline-normal cardiac size (CTR 0.49) with mild unfolding of the aortic knuckle and clear bilateral lung parenchyma.",
        "tri_paraphrase": "severe hypercholesterolemia statin ezetimibe calcium channel blocker and unfolded aortic arch chest scan",
        "dual_paraphrase": "rosuvastatin amlodipine therapy targeting ldl cholesterol 194 and triglycerides",
        "noisy_query": "rosuvastatn amlodipne dyslipidmia aortic knuckle",
    },
    {
        "phenotype_id": "card_acs",
        "category": "cardiology",
        "condition": "Post-Myocardial Infarction Dual Antiplatelet",
        "rx_drugs": [("Aspirin", "75mg", "1 tab OD after lunch"), ("Clopidogrel", "75mg", "1 tab OD"), ("Atorvastatin", "40mg", "1 tab HS")],
        "rx_advice": "Urgent chest pain precautions; cardiac rehabilitation enrollment.",
        "lab_panel": "Acute Coronary & Lipid Panel",
        "lab_values": [("Troponin I", 0.92, "0.00-0.04", "ng/mL", "HIGH"), ("Total Cholesterol", 236.0, "120.0-200.0", "mg/dL", "HIGH"), ("LDL Cholesterol", 148.0, "0.0-100.0", "mg/dL", "HIGH")],
        "img_modality": "Chest X-Ray PA View",
        "img_style": "cxr_pulm_edema",
        "img_finding": "Mild cardiomegaly with bilateral perihilar bat-wing alveolar congestion secondary to post-ischemic ventricular dysfunction.",
        "tri_paraphrase": "myocardial injury dual antiplatelet high-intensity statin troponin elevation and perihilar congestion chest radiograph",
        "dual_paraphrase": "clopidogrel aspirin atorvastatin regimen paired with positive troponin i",
        "noisy_query": "clopidogrl troponn infarction bat-wing congestion",
    },
    {
        "phenotype_id": "card_afib",
        "category": "cardiology",
        "condition": "Atrial Fibrillation with Anticoagulation",
        "rx_drugs": [("Apixaban", "5mg", "1 tab BD"), ("Diltiazem", "60mg", "1 tab BD"), ("Pantoprazole", "40mg", "1 tab OD empty stomach")],
        "rx_advice": "Watch for mucosal bleeding or bruising; check radial pulse rate.",
        "lab_panel": "Arrhythmia & Coagulation Baseline",
        "lab_values": [("Hemoglobin", 12.9, "13.0-17.0", "g/dL", "LOW"), ("Platelets", 225.0, "150.0-400.0", "10^3/uL", "NORMAL"), ("Serum Potassium", 4.1, "3.5-5.0", "mEq/L", "NORMAL")],
        "img_modality": "Chest X-Ray PA View",
        "img_style": "cxr_la_prominence",
        "img_finding": "Mild left atrial border straightening along left heart margin without acute pulmonary edema or pleural effusion.",
        "tri_paraphrase": "rate control anticoagulation atrial arrhythmia mild anemia apixaban diltiazem and left atrial straightening x-ray",
        "dual_paraphrase": "apixaban diltiazem pantoprazole prescription with borderline low hemoglobin 12.9",
        "noisy_query": "apixabn diltiazm atrial fibrilation left atrial",
    },
    # ---- ENDOCRINOLOGY (4) ----
    {
        "phenotype_id": "endo_t2dm_stea",
        "category": "endocrinology",
        "condition": "Type 2 Diabetes with Hepatic Steatosis",
        "rx_drugs": [("Metformin", "500mg", "1 tab BD after meals"), ("Empagliflozin", "10mg", "1 tab OD morning"), ("Atorvastatin", "10mg", "1 tab HS")],
        "rx_advice": "Low-glycemic diet; 150 min weekly exercise; HbA1c recheck in 3 months.",
        "lab_panel": "Glycemic & Metabolic Panel",
        "lab_values": [("Fasting Blood Sugar (FBS)", 218.0, "70.0-99.0", "mg/dL", "HIGH"), ("HbA1c", 8.8, "4.0-5.6", "%", "HIGH"), ("Triglycerides", 254.0, "0.0-150.0", "mg/dL", "HIGH")],
        "img_modality": "Abdominal Ultrasound",
        "img_style": "us_fatty_liver",
        "img_finding": "Diffuse bright echogenic hepatic parenchyma with posterior beam attenuation consistent with Grade II fatty liver steatosis.",
        "tri_paraphrase": "type 2 diabetes metformin sglt2 therapy elevated glycated hemoglobin and bright fatty liver ultrasound",
        "dual_paraphrase": "metformin empagliflozin prescription with fasting glucose 218 hba1c 8.8 and high triglycerides",
        "noisy_query": "metformn hba1c empagliflozn fatty livr steatosis",
    },
    {
        "phenotype_id": "endo_hypergly",
        "category": "endocrinology",
        "condition": "Uncontrolled Hyperglycemia Dual Therapy",
        "rx_drugs": [("Sitagliptin", "100mg", "1 tab OD"), ("Glimepiride", "2mg", "1 tab OD before breakfast"), ("Metformin", "1000mg", "1 tab BD")],
        "rx_advice": "Carry fast-acting glucose for hypoglycemia symptoms; glucometer log.",
        "lab_panel": "Glycemic Control Profile",
        "lab_values": [("Fasting Blood Sugar (FBS)", 264.0, "70.0-99.0", "mg/dL", "HIGH"), ("HbA1c", 9.7, "4.0-5.6", "%", "HIGH"), ("Serum Creatinine", 0.92, "0.60-1.20", "mg/dL", "NORMAL")],
        "img_modality": "Abdominal Ultrasound",
        "img_style": "us_normal_abdomen",
        "img_finding": "Normal hepatic and pancreatic echotexture without steatosis, focal lesion, or biliary ductal dilation.",
        "tri_paraphrase": "poorly controlled blood sugar dpp4 inhibitor sulfonylurea regimen high hba1c and normal abdominal ultrasound",
        "dual_paraphrase": "sitagliptin glimepiride combination with fasting blood sugar above 250",
        "noisy_query": "sitagliptn glimepride hba1c 9.7 hyperglycmia",
    },
    {
        "phenotype_id": "endo_thyroid",
        "category": "endocrinology",
        "condition": "Primary Hypothyroidism with Hyperlipidemia",
        "rx_drugs": [("Levothyroxine", "75mcg", "1 tab OD empty stomach 6am"), ("Atorvastatin", "20mg", "1 tab HS"), ("Vitamin D3", "60000IU", "1 cap weekly")],
        "rx_advice": "Take levothyroxine 45 min before coffee or calcium tablets.",
        "lab_panel": "Thyroid-Associated Lipid Panel",
        "lab_values": [("TSH", 14.8, "0.4-4.2", "mIU/L", "HIGH"), ("Total Cholesterol", 252.0, "120.0-200.0", "mg/dL", "HIGH"), ("LDL Cholesterol", 162.0, "0.0-100.0", "mg/dL", "HIGH")],
        "img_modality": "Neck & Thyroid Ultrasound",
        "img_style": "us_thyroid_hetero",
        "img_finding": "Mildly bulky thyroid gland with heterogeneous micronodular parenchyma and increased vascularity suggesting thyroiditis.",
        "tri_paraphrase": "elevated tsh hypothyroidism thyroid hormone replacement secondary hypercholesterolemia and heterogeneous thyroid ultrasound",
        "dual_paraphrase": "levothyroxine morning dosing with tsh 14.8 and elevated ldl",
        "noisy_query": "levothyroxne tsh 14.8 thyroiditis cholesrol",
    },
    {
        "phenotype_id": "endo_metab",
        "category": "endocrinology",
        "condition": "Insulin-Resistant Metabolic Syndrome",
        "rx_drugs": [("Pioglitazone", "15mg", "1 tab OD"), ("Fenofibrate", "145mg", "1 tab OD"), ("Metformin", "850mg", "1 tab BD")],
        "rx_advice": "Calorie deficit diet; limit refined carbohydrates and fructose.",
        "lab_panel": "Metabolic Syndrome Profile",
        "lab_values": [("Triglycerides", 342.0, "0.0-150.0", "mg/dL", "HIGH"), ("Fasting Blood Sugar (FBS)", 156.0, "70.0-99.0", "mg/dL", "HIGH"), ("HbA1c", 7.4, "4.0-5.6", "%", "HIGH")],
        "img_modality": "Abdominal Ultrasound",
        "img_style": "us_fatty_mild",
        "img_finding": "Grade I mild diffuse hepatic echogenicity with normal portal vein caliber and mild visceral adiposity.",
        "tri_paraphrase": "metabolic insulin resistance fibrate thiazolidinedione therapy severe hypertriglyceridemia and mild fatty liver scan",
        "dual_paraphrase": "fenofibrate pioglitazone treatment with triglycerides 342 and borderline diabetes",
        "noisy_query": "pioglitazne fenofibrte triglycrides 342",
    },
    # ---- HEPATOLOGY (4) ----
    {
        "phenotype_id": "hep_cirrh",
        "category": "hepatology",
        "condition": "Decompensated Cirrhosis with Ascites",
        "rx_drugs": [("Spironolactone", "100mg", "1 tab OD morning"), ("Propranolol", "40mg", "1 tab BD"), ("Lactulose", "30mL", "HS bedtime syrup")],
        "rx_advice": "Target 2-3 soft stools daily; strict salt and alcohol abstinence.",
        "lab_panel": "Hepatic Decompensation Panel",
        "lab_values": [("Total Bilirubin", 3.9, "0.2-1.2", "mg/dL", "HIGH"), ("ALT (SGPT)", 114.0, "7.0-56.0", "U/L", "HIGH"), ("Platelets", 94.0, "150.0-400.0", "10^3/uL", "LOW")],
        "img_modality": "Hepatobiliary Ultrasound",
        "img_style": "us_cirrhosis_ascites",
        "img_finding": "Coarse nodular hepatic surface with shrunken right lobe, splenomegaly, and moderate anechoic free peritoneal ascitic fluid.",
        "tri_paraphrase": "portal hypertension cirrhosis ascites beta blocker lactulose hyperbilirubinemia thrombocytopenia and nodular liver ultrasound",
        "dual_paraphrase": "spironolactone propranolol therapy for ascites with bilirubin 3.9 and low platelets",
        "noisy_query": "spironolactne propranolol cirhosis ascits bilirubn",
    },
    {
        "phenotype_id": "hep_acute",
        "category": "hepatology",
        "condition": "Acute Hepatocellular Hepatitis",
        "rx_drugs": [("Tenofovir", "300mg", "1 tab OD"), ("Ursodeoxycholic Acid", "300mg", "1 tab BD"), ("Ondansetron", "4mg", "1 tab SOS nausea")],
        "rx_advice": "Avoid hepatotoxins and acetaminophen; repeat LFT weekly.",
        "lab_panel": "Acute Liver Function Panel",
        "lab_values": [("ALT (SGPT)", 412.0, "7.0-56.0", "U/L", "HIGH"), ("AST (SGOT)", 356.0, "10.0-40.0", "U/L", "HIGH"), ("Total Bilirubin", 4.7, "0.2-1.2", "mg/dL", "HIGH")],
        "img_modality": "Abdominal Ultrasound",
        "img_style": "us_hepatitis_enlarged",
        "img_finding": "Hepatomegaly with diffusely decreased hypoechoic parenchymal echogenicity and bright starry-sky portal venule walls.",
        "tri_paraphrase": "acute transaminitis antiviral ursodiol therapy jaundiced bilirubin spike and hypoechoic enlarged liver ultrasound",
        "dual_paraphrase": "tenofovir ursodeoxycholic acid prescription with alt above 400 and ast 356",
        "noisy_query": "tenofovr ursodiol hepatits alt 412 bilirubn",
    },
    {
        "phenotype_id": "hep_stone",
        "category": "hepatology",
        "condition": "Symptomatic Cholelithiasis",
        "rx_drugs": [("Ursodeoxycholic Acid", "300mg", "1 tab HS"), ("Hyoscine", "10mg", "1 tab TDS pain"), ("Pantoprazole", "40mg", "1 tab OD")],
        "rx_advice": "Strict low-fat meals; surgical evaluation if fever or Murphy sign develops.",
        "lab_panel": "Biliary & Hepatic Enzyme Panel",
        "lab_values": [("Total Bilirubin", 2.2, "0.2-1.2", "mg/dL", "HIGH"), ("ALT (SGPT)", 78.0, "7.0-56.0", "U/L", "HIGH"), ("White Blood Cell Count (WBC)", 10.2, "4.0-11.0", "10^3/uL", "NORMAL")],
        "img_modality": "Hepatobiliary Ultrasound",
        "img_style": "us_gallstone",
        "img_finding": "Distended gallbladder containing mobile echogenic gallstones casting sharp clean posterior acoustic shadowing; no wall edema.",
        "tri_paraphrase": "biliary colic gallstone antispasmodic ursodiol mild conjugated hyperbilirubinemia and shadowing gallbladder calculus ultrasound",
        "dual_paraphrase": "hyoscine ursodeoxycholic acid pantoprazole slip with bilirubin 2.2 and mild alt elevation",
        "noisy_query": "hyoscne cholelithisis gallstne acoustic shadow",
    },
    {
        "phenotype_id": "hep_mash",
        "category": "hepatology",
        "condition": "Metabolic Steatohepatitis (MASH)",
        "rx_drugs": [("Saroglitazar", "4mg", "1 tab OD"), ("Vitamin E", "400IU", "1 cap OD"), ("Rosuvastatin", "10mg", "1 tab HS")],
        "rx_advice": "Target 7-10% weight reduction; avoid sugary beverages.",
        "lab_panel": "Steatohepatitis Liver & Lipid Panel",
        "lab_values": [("ALT (SGPT)", 96.0, "7.0-56.0", "U/L", "HIGH"), ("AST (SGOT)", 82.0, "10.0-40.0", "U/L", "HIGH"), ("Triglycerides", 224.0, "0.0-150.0", "mg/dL", "HIGH")],
        "img_modality": "Liver Ultrasound",
        "img_style": "us_fatty_liver",
        "img_finding": "Markedly increased hepatorenal echogenic contrast with obscured intrahepatic vessel margins indicating moderate-severe steatohepatitis.",
        "tri_paraphrase": "steatohepatitis saroglitazar antioxidant therapy elevated transaminases and bright hepatorenal contrast ultrasound",
        "dual_paraphrase": "saroglitazar vitamin e prescription with elevated alt 96 ast 82",
        "noisy_query": "saroglitazr steatohepatits alt 96 hepatorenal",
    },
    # ---- HEMATOLOGY (4) ----
    {
        "phenotype_id": "hem_ida",
        "category": "hematology",
        "condition": "Severe Iron Deficiency Anemia",
        "rx_drugs": [("Ferrous Sulfate", "325mg", "1 tab OD with vitamin C"), ("Folic Acid", "5mg", "1 tab OD"), ("Albendazole", "400mg", "1 tab stat")],
        "rx_advice": "Take iron apart from tea/milk; stool may appear dark.",
        "lab_panel": "Anemia & Complete Blood Count",
        "lab_values": [("Hemoglobin", 7.3, "13.0-17.0", "g/dL", "LOW"), ("Platelets", 435.0, "150.0-400.0", "10^3/uL", "HIGH"), ("White Blood Cell Count (WBC)", 6.8, "4.0-11.0", "10^3/uL", "NORMAL")],
        "img_modality": "Abdominal Splenic Ultrasound",
        "img_style": "us_splenomegaly",
        "img_finding": "Borderline-enlarged homogeneous spleen (13.6 cm craniocaudal length); normal liver and no lymphadenopathy.",
        "tri_paraphrase": "microcytic anemia oral iron folate therapy hemoglobin below 8 reactive thrombocytosis and borderline splenic ultrasound",
        "dual_paraphrase": "ferrous sulfate folic acid prescription for severe hemoglobin deficiency 7.3",
        "noisy_query": "ferous sulfate anemia hemoglobn 7.3 splenomegaly",
    },
    {
        "phenotype_id": "hem_sepsis",
        "category": "hematology",
        "condition": "Systemic Bacterial Leukocytosis",
        "rx_drugs": [("Cefuroxime", "500mg", "1 tab BD x 7 days"), ("Paracetamol", "650mg", "1 tab TDS fever"), ("Pantoprazole", "40mg", "1 tab OD")],
        "rx_advice": "Urgent blood culture follow-up; return if hypotension or chills occur.",
        "lab_panel": "Sepsis Hematology Panel",
        "lab_values": [("White Blood Cell Count (WBC)", 22.8, "4.0-11.0", "10^3/uL", "HIGH"), ("Neutrophils", 87.5, "40.0-70.0", "%", "HIGH"), ("Platelets", 128.0, "150.0-400.0", "10^3/uL", "LOW")],
        "img_modality": "Chest X-Ray PA View",
        "img_style": "cxr_hilar_haze",
        "img_finding": "Mild bilateral perihilar vascular haziness without localized lobar consolidation or pneumothorax.",
        "tri_paraphrase": "systemic neutrophilic leukocytosis thrombocytopenia cephalosporin antibiotic antipyretic and bilateral hilar haze chest x-ray",
        "dual_paraphrase": "cefuroxime paracetamol slip with wbc count above 22 and neutrophils 87%",
        "noisy_query": "cefuroxme leukocytoss wbc 22.8 hilar hazines",
    },
    {
        "phenotype_id": "hem_thromb",
        "category": "hematology",
        "condition": "Acute Thrombocytopenia & Plasma Leak",
        "rx_drugs": [("Paracetamol", "500mg", "1 tab SOS fever"), ("ORS Electrolytes", "200mL", "frequent sips"), ("Pantoprazole", "40mg", "1 tab OD")],
        "rx_advice": "Avoid aspirin or ibuprofen completely; daily platelet check.",
        "lab_panel": "Hematology Platelet Monitoring",
        "lab_values": [("Platelets", 56.0, "150.0-400.0", "10^3/uL", "LOW"), ("Hemoglobin", 15.8, "13.0-17.0", "g/dL", "NORMAL"), ("AST (SGOT)", 118.0, "10.0-40.0", "U/L", "HIGH")],
        "img_modality": "Abdominal Ultrasound",
        "img_style": "us_gb_wall_edema",
        "img_finding": "Markedly thickened edematous gallbladder wall (6 mm) with trace pericholecystic fluid rim and mild ascites.",
        "tri_paraphrase": "severe thrombocytopenia hemoconcentration supportive hydration avoiding NSAIDs and gallbladder wall edema ultrasound",
        "dual_paraphrase": "paracetamol ors hydration advice avoiding aspirin with low platelet count 56 and elevated ast",
        "noisy_query": "platelets 56 thrombocytopnia gallblader wall edma",
    },
    {
        "phenotype_id": "hem_poly",
        "category": "hematology",
        "condition": "Polycythemia Vera Cytoreduction",
        "rx_drugs": [("Hydroxyurea", "500mg", "1 cap OD"), ("Aspirin", "75mg", "1 tab OD"), ("Allopurinol", "100mg", "1 tab OD")],
        "rx_advice": "Avoid dehydration and prolonged immobility; check CBC biweekly.",
        "lab_panel": "Myeloproliferative Blood Count",
        "lab_values": [("Hemoglobin", 18.6, "13.0-17.0", "g/dL", "HIGH"), ("Platelets", 520.0, "150.0-400.0", "10^3/uL", "HIGH"), ("Uric Acid", 7.9, "3.5-7.2", "mg/dL", "HIGH")],
        "img_modality": "Abdominal Splenic Ultrasound",
        "img_style": "us_splenomegaly_marked",
        "img_finding": "Markedly enlarged spleen (16.4 cm) extending below left costal margin with homogeneous parenchymal echo.",
        "tri_paraphrase": "erythrocytosis thrombocytosis hydroxyurea cytoreduction low-dose aspirin and marked splenomegaly ultrasound",
        "dual_paraphrase": "hydroxyurea allopurinol prescription with hemoglobin 18.6 and platelets 520",
        "noisy_query": "hydroxyura polycythemia hemoglobn 18.6 splenomegali",
    },
    # ---- NEUROLOGY (4) ----
    {
        "phenotype_id": "neur_ischemic",
        "category": "neurology",
        "condition": "Acute MCA Ischemic Stroke",
        "rx_drugs": [("Alteplase", "0.9mg/kg", "IV bolus + infusion"), ("Aspirin", "150mg", "1 tab OD"), ("Atorvastatin", "80mg", "1 tab HS")],
        "rx_advice": "Strict BP control below 180/105; dysphagia screen before oral intake.",
        "lab_panel": "Stroke & Coagulation Panel",
        "lab_values": [("LDL Cholesterol", 168.0, "0.0-100.0", "mg/dL", "HIGH"), ("Fasting Blood Sugar (FBS)", 142.0, "70.0-99.0", "mg/dL", "HIGH"), ("Platelets", 215.0, "150.0-400.0", "10^3/uL", "NORMAL")],
        "img_modality": "Non-Contrast Brain CT",
        "img_style": "ct_infarct_mca",
        "img_finding": "Wedge-shaped left MCA cortical-subcortical hypodensity with sulcal effacement indicating acute cerebral ischemia.",
        "tri_paraphrase": "ischemic cerebral infarct antiplatelet thrombolysis high-dose statin and wedge brain ct hypodensity",
        "dual_paraphrase": "alteplase aspirin 150mg therapy alongside elevated ldl cholesterol 168",
        "noisy_query": "alteplse ischmic stroke hypodensity ldl 168",
    },
    {
        "phenotype_id": "neur_ich",
        "category": "neurology",
        "condition": "Hypertensive Intracerebral Hemorrhage",
        "rx_drugs": [("Labetalol", "20mg", "IV titration PRN BP"), ("Mannitol", "100mL", "IV TDS osmotherapy"), ("Levetiracetam", "500mg", "1 tab BD")],
        "rx_advice": "ICU neuromonitoring; target systolic BP 140 mmHg.",
        "lab_panel": "Neuro-Critical Coagulation Profile",
        "lab_values": [("Platelets", 112.0, "150.0-400.0", "10^3/uL", "LOW"), ("Serum Sodium", 131.0, "135.0-145.0", "mEq/L", "LOW"), ("Serum Creatinine", 1.35, "0.60-1.20", "mg/dL", "HIGH")],
        "img_modality": "Non-Contrast Brain CT",
        "img_style": "ct_hemorrhage",
        "img_finding": "Acute hyperdense lentiform intracerebral hematoma (4.2 cm) with surrounding perilesional edema and mild midline shift.",
        "tri_paraphrase": "basal ganglia bleed mannitol osmotherapy labetalol seizure prophylaxis and hyperdense brain ct hematoma",
        "dual_paraphrase": "labetalol mannitol levetiracetam regimen with thrombocytopenia 112 and hyponatremia",
        "noisy_query": "labetall manitol intracerebral hemmorhage ct",
    },
    {
        "phenotype_id": "neur_ms",
        "category": "neurology",
        "condition": "Relapsing-Remitting Demyelination",
        "rx_drugs": [("Methylprednisolone", "1000mg", "IV OD x 3 days"), ("Dimethyl Fumarate", "240mg", "1 cap BD"), ("Vitamin D3", "60000IU", "weekly")],
        "rx_advice": "Report visual blurring or sensory paresthesia; check lymphocyte count.",
        "lab_panel": "Neuro-Inflammatory Baseline",
        "lab_values": [("White Blood Cell Count (WBC)", 5.2, "4.0-11.0", "10^3/uL", "NORMAL"), ("TSH", 2.4, "0.4-4.2", "mIU/L", "NORMAL"), ("Hemoglobin", 13.4, "13.0-17.0", "g/dL", "NORMAL")],
        "img_modality": "Brain FLAIR MRI",
        "img_style": "mri_demyelination",
        "img_finding": "Multiple periventricular ovoid T2/FLAIR hyperintense white-matter plaques oriented perpendicular to corpus callosum.",
        "tri_paraphrase": "demyelinating relapse high-dose methylprednisolone dimethyl fumarate and periventricular flair white matter plaques mri",
        "dual_paraphrase": "dimethyl fumarate pulse methylprednisolone prescription with baseline normal cbc",
        "noisy_query": "methylprednsolone demyelination periventricular flair mri",
    },
    {
        "phenotype_id": "neur_glioma",
        "category": "neurology",
        "condition": "Temporal Lobe Mass & Focal Seizures",
        "rx_drugs": [("Levetiracetam", "750mg", "1 tab BD"), ("Dexamethasone", "4mg", "1 tab TDS taper"), ("Lacosamide", "100mg", "1 tab BD")],
        "rx_advice": "No driving until seizure-free; neurosurgical oncology consult.",
        "lab_panel": "Pre-Operative Neuro Panel",
        "lab_values": [("Serum Sodium", 133.0, "135.0-145.0", "mEq/L", "LOW"), ("Fasting Blood Sugar (FBS)", 148.0, "70.0-99.0", "mg/dL", "HIGH"), ("ALT (SGPT)", 42.0, "7.0-56.0", "U/L", "NORMAL")],
        "img_modality": "Contrast Brain MRI",
        "img_style": "mri_glioma",
        "img_finding": "Ring-enhancing right temporal intra-axial lesion with necrotic core and vasogenic mass effect.",
        "tri_paraphrase": "focal epilepsy antiepileptic dexamethasone edema control and ring-enhancing brain lesion mri",
        "dual_paraphrase": "levetiracetam lacosamide dexamethasone dosing with steroid-induced hyperglycemia",
        "noisy_query": "levetiracetm lacosamde ring-enhancing temporal mri",
    },
    # ---- RHEUMATOLOGY (4) ----
    {
        "phenotype_id": "rheu_ra",
        "category": "rheumatology",
        "condition": "Seropositive Rheumatoid Arthritis",
        "rx_drugs": [("Methotrexate", "15mg", "once weekly Tuesday"), ("Folic Acid", "5mg", "weekly Friday"), ("Hydroxychloroquine", "200mg", "1 tab BD")],
        "rx_advice": "Monitor liver enzymes every 8 weeks; annual retinal screening.",
        "lab_panel": "Autoimmune Inflammatory Arthritis Panel",
        "lab_values": [("Hemoglobin", 10.6, "13.0-17.0", "g/dL", "LOW"), ("Platelets", 448.0, "150.0-400.0", "10^3/uL", "HIGH"), ("ALT (SGPT)", 38.0, "7.0-56.0", "U/L", "NORMAL")],
        "img_modality": "Bilateral Hand & Wrist X-Ray",
        "img_style": "xr_ra_erosion",
        "img_finding": "Periarticular osteopenia with symmetric MCP/PIP joint space narrowing and marginal carpal bone erosions.",
        "tri_paraphrase": "inflammatory polyarthritis methotrexate hydroxychloroquine anemia of chronic disease and marginal carpal erosions x-ray",
        "dual_paraphrase": "weekly methotrexate folic acid hydroxychloroquine slip with low hemoglobin 10.6 and thrombocytosis",
        "noisy_query": "methotrexte hydrochloroquine rheumatoid mcp erosions",
    },
    {
        "phenotype_id": "rheu_gout",
        "category": "rheumatology",
        "condition": "Chronic Tophaceous Gouty Arthropathy",
        "rx_drugs": [("Febuxostat", "40mg", "1 tab OD"), ("Colchicine", "0.5mg", "1 tab BD flare"), ("Etoricoxib", "60mg", "1 tab OD x 5 days")],
        "rx_advice": "Avoid purine-rich organ meats and alcohol; increase fluids.",
        "lab_panel": "Urate & Renal Joint Profile",
        "lab_values": [("Uric Acid", 10.4, "3.5-7.2", "mg/dL", "HIGH"), ("Serum Creatinine", 1.44, "0.60-1.20", "mg/dL", "HIGH"), ("White Blood Cell Count (WBC)", 12.1, "4.0-11.0", "10^3/uL", "HIGH")],
        "img_modality": "First MTP Foot X-Ray",
        "img_style": "xr_gout_mtp",
        "img_finding": "Punched-out juxta-articular erosions with overhanging Martel edge at first MTP joint and dense periarticular tophus.",
        "tri_paraphrase": "acute podagra hyperuricemia urate-lowering febuxostat colchicine and punched-out mtp erosion foot radiograph",
        "dual_paraphrase": "febuxostat colchicine etoricoxib therapy with uric acid 10.4 and mild creatinine rise",
        "noisy_query": "febuxostt colchcine tophus uric acid 10.4",
    },
    {
        "phenotype_id": "rheu_oa",
        "category": "rheumatology",
        "condition": "Advanced Bilateral Knee Osteoarthritis",
        "rx_drugs": [("Glucosamine", "1500mg", "1 tab OD"), ("Duloxetine", "30mg", "1 cap OD"), ("Topical Diclofenac", "1%", "apply BD knee")],
        "rx_advice": "Quadriceps isometric strengthening; avoid prolonged squatting.",
        "lab_panel": "Degenerative Joint Safety Baseline",
        "lab_values": [("Hemoglobin", 13.5, "13.0-17.0", "g/dL", "NORMAL"), ("Serum Creatinine", 0.88, "0.60-1.20", "mg/dL", "NORMAL"), ("Uric Acid", 5.4, "3.5-7.2", "mg/dL", "NORMAL")],
        "img_modality": "Standing Knee AP X-Ray",
        "img_style": "xr_oa_joint",
        "img_finding": "Severe medial tibiofemoral joint-space narrowing with subchondral sclerosis, osteophytes, and subchondral cysts.",
        "tri_paraphrase": "degenerative knee pain duloxetine topical nsaid normal inflammatory labs and medial joint narrowing osteophytes x-ray",
        "dual_paraphrase": "duloxetine glucosamine topical diclofenac prescription with preserved renal creatinine",
        "noisy_query": "osteophytes tibiofemoral duloxetne knee osteoarthritis",
    },
    {
        "phenotype_id": "rheu_axspa",
        "category": "rheumatology",
        "condition": "Axial Spondyloarthritis with Sacroiliitis",
        "rx_drugs": [("Sulfasalazine", "500mg", "1 tab BD"), ("Naproxen", "500mg", "1 tab BD after food"), ("Pantoprazole", "40mg", "1 tab OD")],
        "rx_advice": "Daily spinal extension physiotherapy; monitor morning stiffness.",
        "lab_panel": "Axial Inflammatory Profile",
        "lab_values": [("Hemoglobin", 11.9, "13.0-17.0", "g/dL", "LOW"), ("White Blood Cell Count (WBC)", 10.8, "4.0-11.0", "10^3/uL", "NORMAL"), ("Platelets", 385.0, "150.0-400.0", "10^3/uL", "NORMAL")],
        "img_modality": "Pelvis & SI Joint X-Ray",
        "img_style": "xr_sacroiliitis",
        "img_finding": "Bilateral Grade III sacroiliac joint sclerosis, subchondral irregularity, and partial ankylosing bridging.",
        "tri_paraphrase": "inflammatory back stiffness sulfasalazine naproxen mild anemia and bilateral sacroiliac sclerosis pelvis x-ray",
        "dual_paraphrase": "sulfasalazine naproxen pantoprazole regimen with borderline anemia 11.9",
        "noisy_query": "sulfasalazne naproxen sacroilitis pelvis xray",
    },
    # ---- GASTROENTEROLOGY (4) ----
    {
        "phenotype_id": "gi_panc",
        "category": "gastroenterology",
        "condition": "Acute Interstitial Pancreatitis",
        "rx_drugs": [("Tramadol", "50mg", "1 tab SOS severe pain"), ("Pantoprazole", "40mg", "IV/oral OD"), ("Ondansetron", "4mg", "1 tab TDS")],
        "rx_advice": "NPO with IV crystalloid resuscitation initially; strict alcohol cessation.",
        "lab_panel": "Acute Pancreatic & Metabolic Panel",
        "lab_values": [("White Blood Cell Count (WBC)", 16.5, "4.0-11.0", "10^3/uL", "HIGH"), ("Triglycerides", 580.0, "0.0-150.0", "mg/dL", "HIGH"), ("Fasting Blood Sugar (FBS)", 184.0, "70.0-99.0", "mg/dL", "HIGH")],
        "img_modality": "Abdominal Pancreatic US",
        "img_style": "us_pancreatitis",
        "img_finding": "Diffusely bulky hypoechoic edematous pancreas with indistinct margins and anterior peripancreatic fluid streak.",
        "tri_paraphrase": "epigastric pancreatitis hypertriglyceridemia leukocytosis analgesia antiemetic and bulky edematous pancreas ultrasound",
        "dual_paraphrase": "tramadol pantoprazole ondansetron slip with triglycerides 580 and wbc 16.5",
        "noisy_query": "pancreatits triglycrides 580 tramadl pancreas edma",
    },
    {
        "phenotype_id": "gi_app",
        "category": "gastroenterology",
        "condition": "Acute Uncomplicated Appendicitis",
        "rx_drugs": [("Ceftriaxone", "1g", "IV BD"), ("Metronidazole", "500mg", "IV TDS"), ("Paracetamol", "650mg", "1 tab TDS")],
        "rx_advice": "Nil per oral pending laparoscopic surgical assessment.",
        "lab_panel": "Acute Abdomen Infection Count",
        "lab_values": [("White Blood Cell Count (WBC)", 15.8, "4.0-11.0", "10^3/uL", "HIGH"), ("Neutrophils", 82.0, "40.0-70.0", "%", "HIGH"), ("Hemoglobin", 13.7, "13.0-17.0", "g/dL", "NORMAL")],
        "img_modality": "Right Iliac Fossa Ultrasound",
        "img_style": "us_appendicitis",
        "img_finding": "Non-compressible dilated tubular appendix (10 mm) with targetoid wall thickening and surrounding echogenic fat.",
        "tri_paraphrase": "right lower quadrant infection ceftriaxone metronidazole neutrophilia and non-compressible dilated appendix ultrasound",
        "dual_paraphrase": "ceftriaxone metronidazole antibiotics paired with wbc 15.8 and 82% neutrophils",
        "noisy_query": "ceftriaxne metronidazle apendicitis targetoid",
    },
    {
        "phenotype_id": "gi_ibd",
        "category": "gastroenterology",
        "condition": "Active Ileocolonic Crohn Flare",
        "rx_drugs": [("Mesalamine", "1200mg", "2 tab OD"), ("Budesonide", "9mg", "1 cap OD ileal-release"), ("Azathioprine", "50mg", "1 tab OD")],
        "rx_advice": "Low-residue nutrition during flare; watch for persistent bloody stools.",
        "lab_panel": "Inflammatory Bowel Profile",
        "lab_values": [("Hemoglobin", 9.8, "13.0-17.0", "g/dL", "LOW"), ("Platelets", 470.0, "150.0-400.0", "10^3/uL", "HIGH"), ("White Blood Cell Count (WBC)", 12.6, "4.0-11.0", "10^3/uL", "HIGH")],
        "img_modality": "Bowel Wall Ultrasound",
        "img_style": "us_bowel_thick",
        "img_finding": "Circumferential terminal ileal wall thickening (6.5 mm) with loss of wall stratification and mesenteric creeping fat.",
        "tri_paraphrase": "crohn ileitis mesalamine budesonide azathioprine anemia thrombocytosis and thickened terminal ileum ultrasound",
        "dual_paraphrase": "mesalamine budesonide azathioprine treatment with hemoglobin 9.8 and platelets 470",
        "noisy_query": "mesalamne azathioprne crohn ileal thickening",
    },
    {
        "phenotype_id": "gi_divert",
        "category": "gastroenterology",
        "condition": "Left Sigmoid Acute Diverticulitis",
        "rx_drugs": [("Ciprofloxacin", "500mg", "1 tab BD x 7 days"), ("Metronidazole", "400mg", "1 tab TDS x 7 days"), ("Drotaverine", "40mg", "1 tab BD")],
        "rx_advice": "Clear liquid diet 48h then gradual soluble fiber; report fever spike.",
        "lab_panel": "Colonic Inflammatory Panel",
        "lab_values": [("White Blood Cell Count (WBC)", 14.9, "4.0-11.0", "10^3/uL", "HIGH"), ("Neutrophils", 79.0, "40.0-70.0", "%", "HIGH"), ("Serum Creatinine", 0.96, "0.60-1.20", "mg/dL", "NORMAL")],
        "img_modality": "Abdominal Colon Ultrasound",
        "img_style": "us_diverticulitis",
        "img_finding": "Segmental hypoechoic sigmoid colon wall thickening with inflamed echogenic diverticular outpouching.",
        "tri_paraphrase": "left iliac colitis ciprofloxacin metronidazole neutrophilic leukocytosis and sigmoid diverticular wall thickening ultrasound",
        "dual_paraphrase": "ciprofloxacin metronidazole antispasmodic regimen with wbc 14.9 and neutrophils 79",
        "noisy_query": "ciprofloxacn diverticulits sigmoid thickening wbc",
    },
    # ---- INFECTIOUS DISEASES (4) ----
    {
        "phenotype_id": "inf_tb",
        "category": "infectious",
        "condition": "Pulmonary Apical Tuberculosis Cavitation",
        "rx_drugs": [("Rifampicin", "600mg", "1 cap OD fasting"), ("Isoniazid", "300mg", "1 tab OD"), ("Ethambutol", "800mg", "1 tab OD")],
        "rx_advice": "Airborne isolation counseling; monthly liver function monitoring.",
        "lab_panel": "Mycobacterial & Hepatic Safety Panel",
        "lab_values": [("White Blood Cell Count (WBC)", 11.9, "4.0-11.0", "10^3/uL", "HIGH"), ("Hemoglobin", 10.9, "13.0-17.0", "g/dL", "LOW"), ("ALT (SGPT)", 44.0, "7.0-56.0", "U/L", "NORMAL")],
        "img_modality": "Chest X-Ray PA View",
        "img_style": "cxr_tb_cavity",
        "img_finding": "Thick-walled right upper-lobe apical cavitary lesion with surrounding fibronodular opacities.",
        "tri_paraphrase": "pulmonary tuberculosis rifampicin isoniazid anemia and right apical cavitary chest x-ray",
        "dual_paraphrase": "rifampicin isoniazid ethambutol regimen with hemoglobin 10.9 and elevated wbc",
        "noisy_query": "rifampicn isoniazd apical cavity tuberculoss",
    },
    {
        "phenotype_id": "inf_pyelo",
        "category": "infectious",
        "condition": "Acute Unilateral Pyelonephritis",
        "rx_drugs": [("Ciprofloxacin", "500mg", "1 tab BD x 10 days"), ("Paracetamol", "650mg", "1 tab TDS fever"), ("Flavoxate", "200mg", "1 tab BD dysuria")],
        "rx_advice": "Urine culture follow-up after antibiotic completion; oral fluids.",
        "lab_panel": "Sepsis & Renal Parenchymal Panel",
        "lab_values": [("White Blood Cell Count (WBC)", 18.6, "4.0-11.0", "10^3/uL", "HIGH"), ("Neutrophils", 86.0, "40.0-70.0", "%", "HIGH"), ("Serum Creatinine", 1.52, "0.60-1.20", "mg/dL", "HIGH")],
        "img_modality": "Renal Ultrasound",
        "img_style": "us_pyelonephritis",
        "img_finding": "Unilaterally swollen left kidney with focal hypoechoic wedges and loss of corticomedullary contrast.",
        "tri_paraphrase": "upper urinary sepsis fluoroquinolone neutrophilia and focal wedge renal cortical swelling ultrasound",
        "dual_paraphrase": "ciprofloxacin flavoxate prescription with wbc 18.6 neutrophils 86 and creatinine 1.52",
        "noisy_query": "pyelonephrits ciprofloxacn neutrophls renal wedge",
    },
    {
        "phenotype_id": "inf_abscess",
        "category": "infectious",
        "condition": "Amoebic Right Lobe Liver Abscess",
        "rx_drugs": [("Metronidazole", "750mg", "1 tab TDS x 10 days"), ("Diloxanide", "500mg", "1 tab TDS x 10 days"), ("Paracetamol", "500mg", "1 tab TDS")],
        "rx_advice": "Follow-up hepatic ultrasound at day 7; monitor right subcostal pain.",
        "lab_panel": "Hepatic Infection Profile",
        "lab_values": [("White Blood Cell Count (WBC)", 19.2, "4.0-11.0", "10^3/uL", "HIGH"), ("ALT (SGPT)", 92.0, "7.0-56.0", "U/L", "HIGH"), ("Total Bilirubin", 1.9, "0.2-1.2", "mg/dL", "HIGH")],
        "img_modality": "Hepatobiliary Ultrasound",
        "img_style": "us_liver_abscess",
        "img_finding": "Well-demarcated solitary round hypoechoic right hepatic lobe abscess cavity (6.8 cm) with distal acoustic enhancement.",
        "tri_paraphrase": "hepatic abscess metronidazole diloxanide leukocytosis transaminitis and solitary right lobe liver cavity ultrasound",
        "dual_paraphrase": "metronidazole diloxanide regimen paired with wbc 19.2 and alt 92",
        "noisy_query": "metronidazle liver absces hypoechoic wbc 19.2",
    },
    {
        "phenotype_id": "inf_malaria",
        "category": "infectious",
        "condition": "Severe Febrile Malaria with Splenomegaly",
        "rx_drugs": [("Artesunate", "120mg", "IV 0/12/24h protocol"), ("Doxycycline", "100mg", "1 cap BD x 7 days"), ("Ondansetron", "4mg", "1 tab BD")],
        "rx_advice": "Daily parasite smear & hematocrit checks; monitor urine color.",
        "lab_panel": "Febrile Hemolysis & Platelet Count",
        "lab_values": [("Hemoglobin", 8.4, "13.0-17.0", "g/dL", "LOW"), ("Platelets", 68.0, "150.0-400.0", "10^3/uL", "LOW"), ("Total Bilirubin", 3.1, "0.2-1.2", "mg/dL", "HIGH")],
        "img_modality": "Abdominal Splenic Ultrasound",
        "img_style": "us_malaria_spleen",
        "img_finding": "Congested enlarged spleen (15.2 cm) with mild periportal brightness and normal biliary tract.",
        "tri_paraphrase": "antimalarial artesunate doxycycline hemolytic anemia thrombocytopenia hyperbilirubinemia and congested splenomegaly ultrasound",
        "dual_paraphrase": "artesunate doxycycline prescription with hemoglobin 8.4 platelets 68 and bilirubin 3.1",
        "noisy_query": "artesunte doxycyclne hemoglobn 8.4 splenomegali",
    },
    # ---- UROLOGY (4) ----
    {
        "phenotype_id": "uro_bph",
        "category": "urology",
        "condition": "Benign Prostatic Hyperplasia Retention",
        "rx_drugs": [("Tamsulosin", "0.4mg", "1 cap HS"), ("Finasteride", "5mg", "1 tab OD"), ("Solifenacin", "5mg", "1 tab OD")],
        "rx_advice": "Avoid evening anticholinergics/decongestants; double-voiding habit.",
        "lab_panel": "Lower Urinary Obstruction Panel",
        "lab_values": [("Serum Creatinine", 1.24, "0.60-1.20", "mg/dL", "HIGH"), ("Blood Urea Nitrogen (BUN)", 24.0, "7.0-20.0", "mg/dL", "HIGH"), ("Estimated GFR (eGFR)", 62.0, "90.0-120.0", "mL/min/1.73m2", "LOW")],
        "img_modality": "Pelvic & Prostatic Ultrasound",
        "img_style": "us_bph_prostate",
        "img_finding": "Enlarged prostate (58 mL) with intravesical prostatic protrusion and thickened trabeculated bladder wall.",
        "tri_paraphrase": "prostate outflow obstruction alpha blocker 5-ari finasteride mild azotemia and intravesical protrusion pelvic ultrasound",
        "dual_paraphrase": "tamsulosin finasteride solifenacin therapy with creatinine 1.24 and bun 24",
        "noisy_query": "finasterde tamsulsin prostatic protrusion bladder",
    },
    {
        "phenotype_id": "uro_adpkd",
        "category": "urology",
        "condition": "Autosomal Dominant Polycystic Kidneys",
        "rx_drugs": [("Tolvaptan", "30mg", "1 tab AM / 15mg PM"), ("Ramipril", "5mg", "1 tab OD"), ("Sodium Citrate", "1g", "1 tab BD")],
        "rx_advice": "High water intake throughout day; monthly liver enzyme safety test.",
        "lab_panel": "Cystic Nephropathy Panel",
        "lab_values": [("Serum Creatinine", 2.38, "0.60-1.20", "mg/dL", "HIGH"), ("Estimated GFR (eGFR)", 29.0, "90.0-120.0", "mL/min/1.73m2", "LOW"), ("Serum Potassium", 4.6, "3.5-5.0", "mEq/L", "NORMAL")],
        "img_modality": "Renal Polycystic Ultrasound",
        "img_style": "us_adpkd_cysts",
        "img_finding": "Bilateral markedly enlarged kidneys replaced by innumerable thin-walled anechoic cortical cysts of varying size.",
        "tri_paraphrase": "polycystic kidney progression tolvaptan v2 antagonist ramipril reduced egfr and bilateral multiple renal cysts ultrasound",
        "dual_paraphrase": "tolvaptan ramipril prescription paired with creatinine 2.38 and egfr 29",
        "noisy_query": "tolvaptn polycystic kidney cysts egfr 29",
    },
    {
        "phenotype_id": "uro_vesical",
        "category": "urology",
        "condition": "Large Vesical Bladder Calculus",
        "rx_drugs": [("Potassium Citrate", "1080mg", "1 tab TDS"), ("Ofloxacin", "200mg", "1 tab BD x 5 days"), ("Drotaverine", "40mg", "1 tab SOS")],
        "rx_advice": "Strain urine; urology cystolithotripsy follow-up scheduled.",
        "lab_panel": "Bladder Calculus Urine Profile",
        "lab_values": [("Uric Acid", 9.1, "3.5-7.2", "mg/dL", "HIGH"), ("White Blood Cell Count (WBC)", 11.6, "4.0-11.0", "10^3/uL", "HIGH"), ("Serum Creatinine", 1.12, "0.60-1.20", "mg/dL", "NORMAL")],
        "img_modality": "Pelvic Bladder Ultrasound",
        "img_style": "us_vesical_stone",
        "img_finding": "Solitary mobile 18 mm echogenic calculus inside urinary bladder lumen casting broad posterior acoustic shadow.",
        "tri_paraphrase": "urinary bladder stone alkalinization potassium citrate ofloxacin hyperuricemia and intravesical shadowing calculus ultrasound",
        "dual_paraphrase": "potassium citrate ofloxacin therapy with uric acid 9.1 and mild leukocytosis",
        "noisy_query": "ofloxacn vesical stone bladder calculus uric acid",
    },
    {
        "phenotype_id": "uro_retention",
        "category": "urology",
        "condition": "Atonic Bladder Post-Void Retention",
        "rx_drugs": [("Bethanechol", "25mg", "1 tab TDS before food"), ("Silodosin", "8mg", "1 cap OD"), ("Nitrofurantoin", "100mg", "1 cap BD")],
        "rx_advice": "Timed voiding every 3 hours; clean intermittent catheterization training.",
        "lab_panel": "Voiding Retention Safety Panel",
        "lab_values": [("Blood Urea Nitrogen (BUN)", 28.0, "7.0-20.0", "mg/dL", "HIGH"), ("Serum Sodium", 137.0, "135.0-145.0", "mEq/L", "NORMAL"), ("White Blood Cell Count (WBC)", 12.9, "4.0-11.0", "10^3/uL", "HIGH")],
        "img_modality": "Pre/Post-Void Pelvic US",
        "img_style": "us_distended_bladder",
        "img_finding": "Severely overdistended smooth-walled anechoic urinary bladder containing 640 mL post-void residual volume.",
        "tri_paraphrase": "detrusor underactivity cholinergic bethanechol silodosin bladder retention and post-void distended bladder ultrasound",
        "dual_paraphrase": "bethanechol silodosin nitrofurantoin regimen with elevated bun 28 and wbc 12.9",
        "noisy_query": "bethanechl silodosn bladder retention bun 28",
    },
    # ---- ORTHOPEDICS (4) ----
    {
        "phenotype_id": "ort_radius",
        "category": "orthopedics",
        "condition": "Distal Radius Colles Fracture",
        "rx_drugs": [("Aceclofenac", "100mg", "1 tab BD after food"), ("Calcium Carbonate", "500mg", "1 tab BD"), ("Pantoprazole", "40mg", "1 tab OD")],
        "rx_advice": "Below-elbow slab elevation; active finger ROM exercises daily.",
        "lab_panel": "Trauma Pre-Cast Safety Panel",
        "lab_values": [("Hemoglobin", 13.9, "13.0-17.0", "g/dL", "NORMAL"), ("Platelets", 240.0, "150.0-400.0", "10^3/uL", "NORMAL"), ("Serum Creatinine", 0.86, "0.60-1.20", "mg/dL", "NORMAL")],
        "img_modality": "Wrist & Forearm AP/Lat X-Ray",
        "img_style": "xr_radius_fx",
        "img_finding": "Transverse metaphyseal fracture of distal radius with dorsal cortical comminution and apex-volar angulation.",
        "tri_paraphrase": "colles wrist fracture aceclofenac calcium immobilization and dorsal distal radius cortical break x-ray",
        "dual_paraphrase": "aceclofenac calcium carbonate pantoprazole prescription with normal trauma baseline",
        "noisy_query": "aceclofenc colles distal radius fracture xray",
    },
    {
        "phenotype_id": "ort_lumbar",
        "category": "orthopedics",
        "condition": "Lumbar L4-L5 Disc Degeneration",
        "rx_drugs": [("Pregabalin", "75mg", "1 cap HS"), ("Thiocolchicoside", "4mg", "1 tab BD"), ("Etoricoxib", "60mg", "1 tab OD")],
        "rx_advice": "Core stabilization physiotherapy; avoid heavy forward flexion lifting.",
        "lab_panel": "Neuropathic Back Pain Baseline",
        "lab_values": [("Fasting Blood Sugar (FBS)", 94.0, "70.0-99.0", "mg/dL", "NORMAL"), ("Serum Creatinine", 0.91, "0.60-1.20", "mg/dL", "NORMAL"), ("ALT (SGPT)", 26.0, "7.0-56.0", "U/L", "NORMAL")],
        "img_modality": "Lumbar Spine Lateral X-Ray",
        "img_style": "xr_lumbar_disc",
        "img_finding": "Loss of lumbar lordosis with marked L4-L5 intervertebral disc space collapse and anterior marginal osteophyte lipping.",
        "tri_paraphrase": "sciatica neuropathic backache pregabalin muscle relaxant and l4-l5 intervertebral disc narrowing lumbar x-ray",
        "dual_paraphrase": "pregabalin thiocolchicoside etoricoxib slip with normal metabolic safety panel",
        "noisy_query": "pregabaln thiocolchicosde lumbar disc l4-l5",
    },
    {
        "phenotype_id": "ort_hip",
        "category": "orthopedics",
        "condition": "Osteoporotic Femoral Neck Fracture",
        "rx_drugs": [("Alendronate", "70mg", "once weekly fasting upright"), ("Cholecalciferol", "60000IU", "1 cap weekly"), ("Tramadol", "50mg", "1 tab BD pain")],
        "rx_advice": "Strict fall-prevention home proofing; remain upright 30 min post-bisphosphonate.",
        "lab_panel": "Fragility Fracture Surgical Panel",
        "lab_values": [("Hemoglobin", 10.4, "13.0-17.0", "g/dL", "LOW"), ("Serum Potassium", 3.4, "3.5-5.0", "mEq/L", "LOW"), ("Serum Creatinine", 1.05, "0.60-1.20", "mg/dL", "NORMAL")],
        "img_modality": "Pelvis & Hip AP X-Ray",
        "img_style": "xr_hip_fx",
        "img_finding": "Displaced subcapital right femoral neck cortical disruption with osteopenic trabecular thinning.",
        "tri_paraphrase": "fragility hip break bisphosphonate alendronate vitamin d mild anemia and femoral neck cortical break x-ray",
        "dual_paraphrase": "alendronate cholecalciferol tramadol prescription with hemoglobin 10.4 and hypokalemia 3.4",
        "noisy_query": "alendronate femoral neck fractre osteoporosis",
    },
    {
        "phenotype_id": "ort_clavicle",
        "category": "orthopedics",
        "condition": "Mid-Shaft Clavicular Fracture",
        "rx_drugs": [("Paracetamol", "650mg", "1 tab TDS"), ("Serratiopeptidase", "10mg", "1 tab BD"), ("Aceclofenac", "100mg", "1 tab BD")],
        "rx_advice": "Broad-arm sling for 4 weeks; neurovascular check of radial pulse.",
        "lab_panel": "Orthopedic Injury Workup",
        "lab_values": [("White Blood Cell Count (WBC)", 9.4, "4.0-11.0", "10^3/uL", "NORMAL"), ("Hemoglobin", 14.1, "13.0-17.0", "g/dL", "NORMAL"), ("Platelets", 268.0, "150.0-400.0", "10^3/uL", "NORMAL")],
        "img_modality": "Clavicle & Shoulder AP X-Ray",
        "img_style": "xr_clavicle_fx",
        "img_finding": "Overriding mid-third clavicular shaft fracture with 1.5 cm superior fragment displacement and intact glenoid.",
        "tri_paraphrase": "shoulder trauma clavicle break sling analgesia and overriding mid-shaft clavicular fracture x-ray",
        "dual_paraphrase": "paracetamol serratiopeptidase aceclofenac therapy with normal blood counts",
        "noisy_query": "serratiopeptidse clavicular fractre mid-shaft",
    },
]

FIRST_NAMES = [
    "Aarav", "Ananya", "Rohan", "Priya", "Vikram", "Sneha", "Kabir", "Meera", "Arjun", "Kavya",
    "Siddharth", "Divya", "Nikhil", "Pooja", "Aditya", "Ritu", "Karan", "Neha", "Manish", "Shreya",
    "Varun", "Ishita", "Deepak", "Swati", "Rahul", "Tanvi", "Suresh", "Lakshmi", "Pranav", "Nandini",
]
LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Nair", "Iyer", "Gupta", "Reddy", "Kulkarni", "Joshi", "Malhotra",
    "Menon", "Bhat", "Desai", "Chopra", "Sinha", "Mishra", "Saxena", "Rao", "Kapoor", "Bansal",
]
DOCTORS = [
    "Dr. A. Deshmukh", "Dr. R. Subramanian", "Dr. K. Chatterjee", "Dr. N. Kulkarni",
    "Dr. P. Verma", "Dr. S. Krishnan", "Dr. M. Sengupta", "Dr. V. Rathore",
]


def inject_ocr_noise(text: str, tier: str, rng: random.Random) -> Tuple[str, float]:
    """
    Simulates realistic optical character recognition noise and returns (noisy_text, confidence).
    """
    if tier == "clean":
        return text, round(rng.uniform(0.90, 0.96), 4)

    p_char = 0.045 if tier == "moderate" else 0.14
    conf = rng.uniform(0.68, 0.82) if tier == "moderate" else rng.uniform(0.42, 0.62)
    swaps = {"o": "0", "0": "O", "l": "1", "1": "l", "s": "5", "e": "c", "i": "l", "a": "o"}
    out = []
    for ch in text:
        low = ch.lower()
        if ch.isalnum() and rng.random() < p_char:
            if low == "m" and rng.random() < 0.5:
                out.append("rn")
            elif low in swaps:
                out.append(swaps[low])
            elif rng.random() < 0.35:
                continue  # dropped character
            else:
                out.append(ch)
        else:
            out.append(ch)
    return "".join(out), round(conf, 4)


def _apply_scan_degradation(img: Image.Image, tier: str, rng: random.Random) -> Image.Image:
    """Applies realistic scanner skew, ink fading, blur, and illumination noise."""
    if tier == "clean":
        return img
    angle = rng.uniform(-1.8, 1.8) if tier == "moderate" else rng.uniform(-4.0, 4.0)
    bg_color = tuple(img.getpixel((5, 5))) if img.mode == "RGB" else 245
    rotated = img.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=bg_color)
    if tier == "degraded":
        rotated = rotated.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.7, 1.2)))
    arr = np.array(rotated, dtype=np.float32)
    sigma = 6.0 if tier == "moderate" else 16.0
    np_rng = np.random.default_rng(rng.randint(1, 100000))
    noise = np_rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def render_rx_image(path: Path, phen: dict, pid: str, pname: str, doc: str, rdate: str, tier: str, rng: random.Random):
    w, h = 640, 760
    paper = (rng.randint(244, 253), rng.randint(242, 252), rng.randint(234, 248))
    img = Image.new("RGB", (w, h), color=paper)
    draw = ImageDraw.Draw(img)
    f_hdr = _get_font(17, bold=True)
    f_sub = _get_font(13)
    f_rx = _get_font(22, bold=True, italic=True)
    f_body = _get_font(15, italic=True)
    ink = (15, 25, 95) if rng.random() < 0.6 else (25, 25, 30)
    if tier == "degraded":
        ink = (95, 105, 140)  # faded ink

    draw.rectangle([(18, 18), (w - 18, 108)], outline=ink, width=2)
    draw.text((34, 28), f"REGIONAL CLINICAL CENTER - {phen['category'].upper()}", fill=ink, font=f_hdr)
    draw.text((34, 54), f"Physician: {doc} | Reg: MED-{rng.randint(100000,999999)}", fill=(40, 40, 45), font=f_sub)
    draw.text((34, 78), f"Patient: {pname} ({pid}) | Date: {rdate}", fill=(40, 40, 45), font=f_sub)
    draw.text((34, 128), "Rx", fill=ink, font=f_rx)
    y = 172
    for idx, (drug, dose, sig) in enumerate(phen["rx_drugs"], 1):
        jx = 48 + rng.randint(-4, 6)
        draw.text((jx, y), f"{idx}. {drug} {dose}", fill=ink, font=f_body)
        draw.text((jx + 22, y + 24), f"Sig: {sig}", fill=ink, font=f_sub)
        y += 66
    draw.text((40, y + 20), f"Advice: {phen['rx_advice']}", fill=(50, 50, 55), font=f_sub)
    img = _apply_scan_degradation(img, tier, rng)
    img.save(path)


def render_lab_image(path: Path, phen: dict, pid: str, pname: str, rdate: str, layout_idx: int, tier: str, rng: random.Random):
    w, h = 680, 760
    img = Image.new("RGB", (w, h), color=(252, 252, 254))
    draw = ImageDraw.Draw(img)
    f_hdr = _get_font(17, bold=True)
    f_b = _get_font(14, bold=True)
    f_reg = _get_font(13)

    if layout_idx == 0:
        draw.rectangle([(16, 16), (w - 16, 92)], fill=(230, 238, 250), outline=(40, 70, 130))
        draw.text((30, 28), f"DIAGNOSTIC PATHOLOGY LAB | {phen['lab_panel'].upper()}", fill=(20, 45, 95), font=f_hdr)
        draw.text((30, 58), f"ID: {pid}   Patient: {pname}   Collected: {rdate}", fill=(30, 30, 35), font=f_reg)
    elif layout_idx == 1:
        draw.line([(20, 80), (w - 20, 80)], fill=(20, 20, 20), width=3)
        draw.text((24, 24), f"CENTRAL CLINICAL DIAGNOSTICS - {phen['lab_panel']}", fill=(15, 15, 15), font=f_hdr)
        draw.text((24, 52), f"Pt Name: {pname} | Lab Ref: {pid} | Date: {rdate}", fill=(50, 50, 50), font=f_reg)
    elif layout_idx == 2:
        draw.rectangle([(16, 16), (w - 16, 720)], outline=(90, 90, 95), width=2)
        draw.text((30, 30), f"BIOCHEMISTRY & HEMATOLOGY REPORT ({phen['lab_panel']})", fill=(20, 20, 20), font=f_b)
        draw.text((30, 56), f"Chart: {pid} / {pname} / {rdate}", fill=(60, 60, 60), font=f_reg)
    elif layout_idx == 3:
        draw.rectangle([(16, 16), (w - 16, 86)], fill=(236, 248, 242), outline=(22, 101, 52))
        draw.text((28, 26), f"METRO REFERENCE LAB SERVICES :: {phen['lab_panel'].upper()}", fill=(20, 83, 45), font=f_hdr)
        draw.text((28, 56), f"MRN: {pid}  |  Subject: {pname}  |  Verified: {rdate}", fill=(40, 50, 45), font=f_reg)
    else:
        draw.rectangle([(16, 16), (w - 16, 88)], fill=(248, 244, 234), outline=(146, 64, 14))
        draw.text((28, 28), f"REGIONAL HEALTH PATHOLOGY NETWORK - {phen['lab_panel']}", fill=(120, 53, 15), font=f_hdr)
        draw.text((28, 58), f"Visit ID: {pid}  ::  Patient: {pname}  ::  Date: {rdate}", fill=(55, 50, 45), font=f_reg)

    y = 122
    draw.text((28, y), "Test Parameter", fill=(10, 10, 10), font=f_b)
    draw.text((320, y), "Result", fill=(10, 10, 10), font=f_b)
    draw.text((430, y), "Ref Range", fill=(10, 10, 10), font=f_b)
    draw.text((575, y), "Flag", fill=(10, 10, 10), font=f_b)
    y += 30
    draw.line([(24, y), (w - 24, y)], fill=(140, 140, 140), width=1)
    y += 16
    for tname, val, ref, unit, flag in phen["lab_values"]:
        col = (180, 25, 25) if flag in ("HIGH", "LOW") else (25, 120, 45)
        draw.text((28, y), tname, fill=(25, 25, 25), font=f_reg)
        draw.text((320, y), f"{val} {unit}", fill=(15, 15, 15), font=f_b)
        draw.text((430, y), ref, fill=(75, 75, 75), font=f_reg)
        draw.text((575, y), f"[{flag}]", fill=col, font=f_b)
        y += 42
    img = _apply_scan_degradation(img, tier, rng)
    img.save(path)


def render_diagnostic_image(path: Path, img_style: str, seed_val: int):
    """
    Renders grayscale 224x224 diagnostic ultrasound or chest X-ray images with
    anatomically and morphologically distinct intensity, spatial, and texture patterns
    per clinical phenotype so pure-pixel visual models can learn real structure.
    """
    S = 224
    np_rng = np.random.default_rng(seed_val)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    nx = (xx - S / 2.0) / (S / 2.0)  # [-1, 1]
    ny = (yy - S / 2.0) / (S / 2.0)

    def ellipse_mask(cx, cy, rx, ry):
        return (((nx - cx) / rx) ** 2 + ((ny - cy) / ry) ** 2) <= 1.0

    def soft_blob(cx, cy, sx, sy):
        return np.exp(-(((nx - cx) ** 2) / (2 * sx ** 2) + ((ny - cy) ** 2) / (2 * sy ** 2)))

    if img_style.startswith("cxr_"):
        # Chest X-Ray base thorax + lung fields + mediastinum + diaphragm
        canvas = np.full((S, S), 145.0, dtype=np.float32)  # soft tissue outer frame
        left_lung = ellipse_mask(-0.36, -0.05, 0.28, 0.52)
        right_lung = ellipse_mask(0.36, -0.05, 0.28, 0.52)
        lungs = left_lung | right_lung
        canvas[lungs] = 36.0  # dark aerated lung fields

        # Rib cage faint horizontal arcs
        rib_wave = 9.0 * np.sin(ny * 22.0 + 2.0 * (nx ** 2))
        canvas[lungs] += rib_wave[lungs]

        # Spine & mediastinum
        spine = np.abs(nx) < 0.08
        canvas[spine] = np.maximum(canvas[spine], 188.0)

        # Heart shadow (varied size by pathology)
        if img_style == "cxr_cardiomegaly":
            heart = ellipse_mask(-0.10, 0.24, 0.36, 0.31)
            canvas[heart] = 210.0
            canvas += 30.0 * soft_blob(0.0, -0.10, 0.22, 0.16)  # upper vessel cephalization
        elif img_style == "cxr_pulm_edema":
            heart = ellipse_mask(-0.08, 0.24, 0.28, 0.27)
            canvas[heart] = 198.0
            # Bat-wing perihilar edema
            canvas += 85.0 * soft_blob(-0.22, 0.02, 0.16, 0.20)
            canvas += 85.0 * soft_blob(0.22, 0.02, 0.16, 0.20)
        elif img_style == "cxr_pneumonia_rll":
            heart = ellipse_mask(-0.06, 0.22, 0.21, 0.24)
            canvas[heart] = 185.0
            # Dense focal right lower-lobe consolidation + patchy texture
            consol = soft_blob(0.35, 0.26, 0.16, 0.17)
            canvas += 135.0 * consol
        elif img_style == "cxr_copd_hyper":
            # Very dark hyperexpanded lungs + narrow heart + low flat diaphragm
            left_h = ellipse_mask(-0.38, -0.02, 0.33, 0.62)
            right_h = ellipse_mask(0.38, -0.02, 0.33, 0.62)
            canvas[left_h | right_h] = 18.0
            heart = ellipse_mask(-0.03, 0.25, 0.14, 0.20)
            canvas[heart] = 175.0
        elif img_style == "cxr_effusion":
            heart = ellipse_mask(-0.05, 0.22, 0.21, 0.24)
            canvas[heart] = 185.0
            # Left basal dense pleural effusion meniscus
            eff = (nx < -0.08) & (ny > 0.18 + 0.28 * (nx + 0.36))
            canvas[eff] = 215.0
        elif img_style == "cxr_bronchitis":
            heart = ellipse_mask(-0.06, 0.22, 0.21, 0.24)
            canvas[heart] = 185.0
            # Mild perihilar airway thickening streaks
            canvas += 42.0 * soft_blob(-0.20, 0.05, 0.11, 0.15)
            canvas += 42.0 * soft_blob(0.20, 0.05, 0.11, 0.15)
        elif img_style == "cxr_hilar_haze":
            heart = ellipse_mask(-0.06, 0.22, 0.21, 0.24)
            canvas[heart] = 185.0
            canvas += 58.0 * soft_blob(-0.24, -0.04, 0.18, 0.18)
            canvas += 58.0 * soft_blob(0.24, -0.04, 0.18, 0.18)
        elif img_style == "cxr_la_prominence":
            heart = ellipse_mask(-0.10, 0.22, 0.24, 0.26)
            canvas[heart] = 192.0
            canvas += 55.0 * soft_blob(-0.22, 0.06, 0.09, 0.09)
        elif img_style == "cxr_tb_cavity":
            heart = ellipse_mask(-0.06, 0.22, 0.20, 0.23)
            canvas[heart] = 185.0
            rim = ellipse_mask(0.32, -0.34, 0.14, 0.12)
            cav = ellipse_mask(0.32, -0.34, 0.07, 0.06)
            canvas[rim] = 195.0
            canvas[cav] = 14.0
        else:  # cxr_normal_aorta
            heart = ellipse_mask(-0.07, 0.23, 0.22, 0.24)
            canvas[heart] = 188.0
            knuckle = ellipse_mask(-0.14, -0.22, 0.09, 0.09)
            canvas[knuckle] = 195.0

        # Diaphragm domes
        if img_style != "cxr_copd_hyper":
            diaph = ny > (0.58 - 0.14 * (1.0 - (nx ** 2)))
            canvas[diaph] = np.maximum(canvas[diaph], 195.0)
        else:
            diaph = ny > 0.72
            canvas[diaph] = np.maximum(canvas[diaph], 190.0)

        exposure_shift = np_rng.uniform(-10.0, 10.0)
        noise = np_rng.normal(0.0, 8.0, size=(S, S)).astype(np.float32)
        arr = np.clip(canvas + exposure_shift + noise, 0, 255).astype(np.uint8)
    elif img_style.startswith(("ct_", "mri_")):
        # Brain CT / MRI axial cranium + parenchyma + pathology signature
        canvas = np.full((S, S), 10.0, dtype=np.float32)
        skull = ellipse_mask(0.0, 0.0, 0.78, 0.88)
        brain = ellipse_mask(0.0, 0.0, 0.68, 0.78)
        if img_style.startswith("ct_"):
            canvas[skull] = 235.0
            canvas[brain] = 88.0
            vent = (ellipse_mask(-0.08, -0.06, 0.06, 0.14) | ellipse_mask(0.08, -0.06, 0.06, 0.14)) & brain
            canvas[vent] = 28.0
            if img_style == "ct_infarct_mca":
                wedge = (nx < -0.18) & (np.abs(ny) < 0.42) & brain
                canvas[wedge] = 44.0
            elif img_style == "ct_hemorrhage":
                clot = ellipse_mask(0.26, -0.02, 0.16, 0.21) & brain
                edema = ellipse_mask(0.26, -0.02, 0.26, 0.30) & brain & (~clot)
                canvas[edema] = 56.0
                canvas[clot] = 245.0
        else:
            canvas[skull] = 48.0
            canvas[brain] = 112.0
            vent = (ellipse_mask(-0.07, -0.05, 0.05, 0.13) | ellipse_mask(0.07, -0.05, 0.05, 0.13)) & brain
            canvas[vent] = 35.0
            if img_style == "mri_demyelination":
                for px, py in [(-0.18, -0.18), (0.19, -0.15), (-0.20, 0.12), (0.17, 0.18), (-0.14, 0.02)]:
                    plaque = ellipse_mask(px, py, 0.07, 0.04) & brain
                    canvas[plaque] = 225.0
            elif img_style == "mri_glioma":
                ring = ellipse_mask(0.32, 0.18, 0.17, 0.15) & brain
                core = ellipse_mask(0.32, 0.18, 0.09, 0.08) & brain
                canvas[ring] = 232.0
                canvas[core] = 38.0
        exposure_shift = np_rng.uniform(-8.0, 8.0)
        noise = np_rng.normal(0.0, 7.0, size=(S, S)).astype(np.float32)
        arr = np.clip(canvas + exposure_shift + noise, 0, 255).astype(np.uint8)
    elif img_style.startswith("xr_"):
        # Musculoskeletal radiograph bone cortex + joint space + arthropathy features
        canvas = np.full((S, S), 28.0, dtype=np.float32)
        if img_style == "xr_ra_erosion":
            for bx in (-0.42, -0.14, 0.14, 0.42):
                prox = (np.abs(nx - bx) < 0.08) & (ny > 0.05) & (ny < 0.72)
                dist = (np.abs(nx - bx) < 0.07) & (ny < -0.04) & (ny > -0.70)
                canvas[prox | dist] = 175.0
                erosion = ellipse_mask(bx + 0.06, 0.04, 0.04, 0.04)
                canvas[erosion] = 45.0
        elif img_style == "xr_gout_mtp":
            shaft = (np.abs(nx) < 0.16) & (np.abs(ny) < 0.75) & (np.abs(ny) > 0.06)
            canvas[shaft] = 195.0
            tophus = ellipse_mask(0.24, 0.02, 0.14, 0.16)
            punched = ellipse_mask(0.11, 0.07, 0.06, 0.06)
            canvas[tophus] = 158.0
            canvas[punched] = 32.0
        elif img_style == "xr_oa_joint":
            femur = (np.abs(nx) < 0.44) & (ny < 0.02) & (ny > -0.75)
            tibia = (np.abs(nx) < 0.44) & (ny > 0.10) & (ny < 0.75)
            medial_narrow = (nx < -0.05) & (nx > -0.45) & (ny >= -0.04) & (ny <= 0.16)
            canvas[femur | tibia] = 192.0
            canvas[medial_narrow] = 228.0
        elif img_style == "xr_sacroiliitis":
            pelvis_l = ellipse_mask(-0.40, 0.08, 0.28, 0.48)
            pelvis_r = ellipse_mask(0.40, 0.08, 0.28, 0.48)
            sacrum = (np.abs(nx) < 0.14) & (np.abs(ny) < 0.52)
            canvas[pelvis_l | pelvis_r | sacrum] = 180.0
            si_l = (np.abs(nx + 0.16) < 0.05) & (np.abs(ny - 0.05) < 0.28)
            si_r = (np.abs(nx - 0.16) < 0.05) & (np.abs(ny - 0.05) < 0.28)
            canvas[si_l | si_r] = 238.0
        elif img_style == "xr_radius_fx":
            rad = (np.abs(nx + 0.12) < 0.14) & (ny > 0.05) & (ny < 0.78)
            dist = (np.abs(nx + 0.06) < 0.16) & (ny < -0.02) & (ny > -0.58)
            ulna = (np.abs(nx - 0.22) < 0.09) & (np.abs(ny) < 0.72)
            canvas[rad | dist | ulna] = 200.0
            fx_gap = (np.abs(ny - 0.01) < 0.03) & (nx < 0.08)
            canvas[fx_gap] = 24.0
        elif img_style == "xr_lumbar_disc":
            for idx_v, vy in enumerate((-0.58, -0.30, -0.02, 0.20, 0.48)):
                vb = (np.abs(nx) < 0.30) & (np.abs(ny - vy) < 0.10)
                canvas[vb] = 192.0
            osteophyte = ellipse_mask(0.32, 0.09, 0.06, 0.04)
            canvas[osteophyte] = 235.0
        elif img_style == "xr_hip_fx":
            acetab = ellipse_mask(-0.18, -0.22, 0.26, 0.26)
            fem_shaft = (np.abs(nx - 0.20 - 0.25 * ny) < 0.14) & (ny > -0.05) & (ny < 0.75)
            canvas[acetab | fem_shaft] = 188.0
            neck_break = (np.abs(nx - 0.04) < 0.04) & (ny > -0.28) & (ny < 0.05)
            canvas[neck_break] = 20.0
        else:  # xr_clavicle_fx
            left_c = (np.abs(ny + 0.28 - 0.15 * nx) < 0.06) & (nx < -0.02) & (nx > -0.78)
            right_c = (np.abs(ny + 0.14 + 0.15 * nx) < 0.06) & (nx > -0.05) & (nx < 0.78)
            canvas[left_c | right_c] = 212.0
        noise = np_rng.normal(0.0, 7.5, size=(S, S)).astype(np.float32)
        arr = np.clip(canvas + noise, 0, 255).astype(np.uint8)
    else:
        # B-Mode Ultrasound fan sector
        r = np.sqrt(nx ** 2 + (ny + 0.95) ** 2)
        theta = np.arctan2(nx, ny + 0.95)
        sector = (r >= 0.22) & (r <= 1.85) & (np.abs(theta) <= 0.62)
        canvas = np.full((S, S), 12.0, dtype=np.float32)
        canvas[sector] = 74.0

        if img_style == "us_ckd_shrunken":
            k1 = ellipse_mask(-0.25, 0.05, 0.17, 0.12) & sector
            k2 = ellipse_mask(0.25, 0.08, 0.17, 0.12) & sector
            canvas[k1 | k2] = 165.0  # bright echogenic small cortex
        elif img_style == "us_aki_enlarged":
            k1 = ellipse_mask(0.0, 0.05, 0.42, 0.26) & sector
            med = ellipse_mask(0.0, 0.05, 0.24, 0.12) & sector
            canvas[k1] = 112.0
            canvas[med] = 48.0
        elif img_style == "us_hydronephrosis":
            k1 = ellipse_mask(0.0, 0.02, 0.36, 0.24) & sector
            canvas[k1] = 118.0
            # Anechoic dilated calyces + bright calculus + acoustic shadow
            pelvis = ellipse_mask(-0.02, 0.02, 0.19, 0.13) & sector
            canvas[pelvis] = 18.0
            stone = ellipse_mask(0.10, -0.05, 0.05, 0.05) & sector
            canvas[stone] = 242.0
            shadow = (np.abs(nx - 0.10) < 0.05) & (ny > -0.02) & sector
            canvas[shadow] = 15.0
        elif img_style == "us_diab_neph":
            k1 = ellipse_mask(0.0, 0.06, 0.26, 0.17) & sector
            canvas[k1] = 148.0
        elif img_style == "us_fatty_liver":
            # Bright upper-half fatty liver + attenuation lower-half
            liver = (ny < 0.22) & sector
            deep = (ny >= 0.22) & sector
            canvas[liver] = 182.0
            canvas[deep] = 46.0
        elif img_style == "us_fatty_mild":
            liver = (ny < 0.28) & sector
            canvas[liver] = 148.0
        elif img_style == "us_normal_abdomen":
            liver = (ny < 0.25) & sector
            canvas[liver] = 104.0
        elif img_style == "us_thyroid_hetero":
            lobe_l = ellipse_mask(-0.24, -0.10, 0.16, 0.22) & sector
            lobe_r = ellipse_mask(0.24, -0.10, 0.16, 0.22) & sector
            canvas[lobe_l | lobe_r] = 135.0
            nod = ellipse_mask(-0.22, -0.12, 0.06, 0.06) & sector
            canvas[nod] = 75.0
        elif img_style == "us_cirrhosis_ascites":
            # Nodular liver + dark anechoic ascites rim
            liver = (ny < 0.18) & (nx < 0.25) & sector
            ascites = (ny > 0.22) & sector
            canvas[liver] = 142.0
            canvas[ascites] = 16.0
        elif img_style == "us_hepatitis_enlarged":
            liver = (ny < 0.35) & sector
            canvas[liver] = 58.0
            # Bright portal venule dots
            for px, py in [(-0.18, -0.1), (0.12, -0.15), (0.0, 0.08), (-0.1, 0.16)]:
                dot = ellipse_mask(px, py, 0.035, 0.035) & sector
                canvas[dot] = 215.0
        elif img_style == "us_gallstone":
            gb = ellipse_mask(0.06, -0.08, 0.20, 0.14) & sector
            canvas[gb] = 20.0
            stone = ellipse_mask(0.06, -0.02, 0.06, 0.05) & sector
            canvas[stone] = 244.0
            shadow = (np.abs(nx - 0.06) < 0.06) & (ny > 0.02) & sector
            canvas[shadow] = 14.0
        elif img_style in ("us_splenomegaly", "us_splenomegaly_marked"):
            rad = 0.28 if img_style == "us_splenomegaly" else 0.44
            spl = ellipse_mask(0.10, 0.05, rad, rad * 0.72) & sector
            canvas[spl] = 132.0
        elif img_style == "us_gb_wall_edema":
            gb_outer = ellipse_mask(0.0, -0.05, 0.26, 0.18) & sector
            gb_inner = ellipse_mask(0.0, -0.05, 0.14, 0.09) & sector
            canvas[gb_outer] = 190.0
            canvas[gb_inner] = 18.0
            fluid = (ny > 0.36) & sector
            canvas[fluid] = 22.0
        elif img_style == "us_pancreatitis":
            panc = ellipse_mask(0.0, -0.04, 0.44, 0.16) & sector
            fluid = (ny > 0.15) & (ny < 0.30) & sector
            canvas[panc] = 44.0
            canvas[fluid] = 18.0
        elif img_style == "us_appendicitis":
            outer = ellipse_mask(0.05, 0.06, 0.18, 0.18) & sector
            lumen = ellipse_mask(0.05, 0.06, 0.08, 0.08) & sector
            halo = ellipse_mask(0.05, 0.06, 0.30, 0.28) & sector & (~outer)
            canvas[halo] = 152.0
            canvas[outer] = 198.0
            canvas[lumen] = 16.0
        elif img_style == "us_bowel_thick":
            bowel = (np.abs(ny - 0.04) < 0.18) & (np.abs(nx) < 0.46) & sector
            lumen = (np.abs(ny - 0.04) < 0.05) & (np.abs(nx) < 0.46) & sector
            canvas[bowel] = 168.0
            canvas[lumen] = 26.0
        elif img_style == "us_diverticulitis":
            colon = ellipse_mask(-0.08, 0.05, 0.30, 0.20) & sector
            div = ellipse_mask(0.18, -0.06, 0.09, 0.09) & sector
            canvas[colon] = 48.0
            canvas[div] = 212.0
        elif img_style == "us_pyelonephritis":
            kid = ellipse_mask(-0.06, 0.04, 0.38, 0.24) & sector
            wedge = (nx > -0.02) & (nx < 0.26) & (np.abs(ny) < 0.16) & sector
            canvas[kid] = 126.0
            canvas[wedge] = 42.0
        elif img_style == "us_liver_abscess":
            liver = (ny < 0.30) & sector
            cav = ellipse_mask(0.16, -0.06, 0.18, 0.18) & sector
            canvas[liver] = 124.0
            canvas[cav] = 22.0
        elif img_style == "us_malaria_spleen":
            spl = ellipse_mask(-0.08, 0.04, 0.42, 0.30) & sector
            canvas[spl] = 108.0
        elif img_style == "us_bph_prostate":
            blad = ellipse_mask(0.0, -0.10, 0.36, 0.24) & sector
            pros = ellipse_mask(0.0, 0.20, 0.24, 0.18) & sector
            canvas[blad] = 18.0
            canvas[pros] = 165.0
        elif img_style == "us_adpkd_cysts":
            kid = ellipse_mask(0.0, 0.04, 0.46, 0.30) & sector
            canvas[kid] = 136.0
            for cx, cy, cr in [(-0.20, -0.04, 0.08), (0.04, 0.06, 0.10), (0.22, -0.02, 0.09), (-0.08, 0.16, 0.07)]:
                canvas[ellipse_mask(cx, cy, cr, cr) & sector] = 14.0
        elif img_style == "us_vesical_stone":
            blad = ellipse_mask(0.0, -0.06, 0.38, 0.28) & sector
            stone = ellipse_mask(0.0, 0.06, 0.09, 0.07) & sector
            shadow = (np.abs(nx) < 0.09) & (ny > 0.10) & sector
            canvas[blad] = 16.0
            canvas[stone] = 246.0
            canvas[shadow] = 12.0
        elif img_style == "us_distended_bladder":
            blad = ellipse_mask(0.0, 0.02, 0.50, 0.38) & sector
            canvas[blad] = 14.0

        # Multiplicative ultrasound speckle inside fan
        speckle = np_rng.gamma(shape=14.0, scale=1.0 / 14.0, size=(S, S)).astype(np.float32)
        canvas[sector] *= speckle[sector]
        arr = np.clip(canvas, 0, 255).astype(np.uint8)

    Image.fromarray(arr, mode="L").save(path)


def generate_expanded_benchmark_cohort(seed: int = 42, output_dir: Path = BENCHMARK_COHORT_DIR) -> Dict[str, Any]:
    """
    Generates 192 synthetic patients (576 tri-modal records) across 12 specialties and
    48 clinical phenotypes (4 patients/phenotype: 2 Train, 1 Val, 1 Test), yielding
    zero test-patient phenotype collision alongside 72 validation and 144 test queries.
    """
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    files_dir = output_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)

    # 48 phenotypes x 4 patients/phenotype = 192 patients (96 train, 48 val, 48 test)
    patient_specs: List[Tuple[str, Dict[str, Any], int]] = []
    shuffled_phs = list(CLINICAL_PHENOTYPES)
    rng.shuffle(shuffled_phs)
    for ph in shuffled_phs:
        patient_specs.append(("train", ph, 0))
        patient_specs.append(("train", ph, 1))
        patient_specs.append(("val", ph, 0))
        patient_specs.append(("test", ph, 0))

    records: List[Dict[str, Any]] = []
    val_queries: List[Dict[str, Any]] = []
    test_queries: List[Dict[str, Any]] = []

    noise_tiers = ["clean", "clean", "moderate", "degraded"]

    for p_idx, (split, phen, rep_idx) in enumerate(patient_specs, start=1):
        pid = f"PID-{phen['category'][:4].upper()}-{split[0].upper()}{p_idx:03d}"
        pname = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        doctor = rng.choice(DOCTORS)
        month = rng.randint(1, 11)
        day = rng.randint(2, 27)
        rx_date = f"2026-{month:02d}-{day:02d}"
        lab_date = f"2026-{month:02d}-{max(1, day - 1):02d}"
        img_date = f"2026-{month:02d}-{max(1, day - 1):02d}"

        # Assign OCR/scan quality tiers per modality
        rx_tier = rng.choice(noise_tiers)
        lab_tier = rng.choice(noise_tiers)
        layout_idx = (p_idx + rep_idx) % 5

        # 1. Handwritten Prescription
        rx_id = f"{pid}_prescription"
        rx_img_path = files_dir / f"{rx_id}.png"
        render_rx_image(rx_img_path, phen, pid, pname, doctor, rx_date, rx_tier, rng)
        rx_clean_txt = (
            f"PRESCRIPTION - {phen['category'].title()} Clinic\n"
            f"Doctor: {doctor}\n"
            f"Patient: {pname} (ID: {pid}) Date: {rx_date}\n"
            + "\n".join(f"- Rx: {d} {dose}, Sig: {sig}" for d, dose, sig in phen["rx_drugs"])
            + f"\nAdvice: {phen['rx_advice']}\n"
            f"Summary: Prescription for {phen['condition']}."
        )
        rx_noisy_txt, rx_conf = inject_ocr_noise(rx_clean_txt, rx_tier, rng)
        (files_dir / f"{rx_id}.txt").write_text(rx_noisy_txt, encoding="utf-8")

        rx_rec = {
            "record_id": rx_id,
            "patient_id": pid,
            "patient_name": pname,
            "split": split,
            "category": phen["category"],
            "phenotype_id": phen["phenotype_id"],
            "condition": phen["condition"],
            "modality": "handwritten_prescription",
            "record_date": rx_date,
            "noise_tier": rx_tier,
            "confidence_score": rx_conf,
            "file_path": str(rx_img_path),
            "extracted_text": rx_noisy_txt,
            "full_text": rx_noisy_txt,
            "clean_reference_text": rx_clean_txt,
            "clinical_summary": f"Prescription for {phen['condition']} ({', '.join(d for d, _, _ in phen['rx_drugs'])}).",
            "detected_medications": [d for d, _, _ in phen["rx_drugs"]],
        }
        records.append(rx_rec)

        # 2. Scanned Lab Report (add small realistic biological jitter to values)
        lab_id = f"{pid}_lab_report"
        lab_img_path = files_dir / f"{lab_id}.png"
        jittered_phen = dict(phen)
        jittered_vals = []
        for tname, val, ref, unit, flag in phen["lab_values"]:
            j_val = round(val * rng.uniform(0.95, 1.05), 2)
            jittered_vals.append((tname, j_val, ref, unit, flag))
        jittered_phen["lab_values"] = jittered_vals
        render_lab_image(lab_img_path, jittered_phen, pid, pname, lab_date, layout_idx, lab_tier, rng)

        lab_clean_txt = (
            f"LAB REPORT - {phen['lab_panel']}\n"
            f"Patient: {pname} (ID: {pid}) Date: {lab_date}\n"
            + "\n".join(f"- {tname}: {val} {unit} (Ref: {ref}) [{flag}]" for tname, val, ref, unit, flag in jittered_vals)
            + f"\nSummary: Laboratory panel consistent with {phen['condition']}."
        )
        lab_noisy_txt, lab_conf = inject_ocr_noise(lab_clean_txt, lab_tier, rng)
        (files_dir / f"{lab_id}.txt").write_text(lab_noisy_txt, encoding="utf-8")

        lab_rec = {
            "record_id": lab_id,
            "patient_id": pid,
            "patient_name": pname,
            "split": split,
            "category": phen["category"],
            "phenotype_id": phen["phenotype_id"],
            "condition": phen["condition"],
            "modality": "scanned_lab_report",
            "record_date": lab_date,
            "noise_tier": lab_tier,
            "confidence_score": lab_conf,
            "file_path": str(lab_img_path),
            "extracted_text": lab_noisy_txt,
            "full_text": lab_noisy_txt,
            "clean_reference_text": lab_clean_txt,
            "clinical_summary": f"{phen['lab_panel']} showing {', '.join(f'{t}={v}[{fl}]' for t, v, _, _, fl in jittered_vals)}.",
            "abnormal_flags": [t for t, _, _, _, fl in jittered_vals if fl in ("HIGH", "LOW")],
        }
        records.append(lab_rec)

        # 3. Diagnostic Image (pure pixel morphology + independent impression text)
        img_id = f"{pid}_image"
        diag_img_path = files_dir / f"{img_id}.png"
        render_diagnostic_image(diag_img_path, phen["img_style"], seed + p_idx * 31)
        img_txt = (
            f"DIAGNOSTIC RADIOLOGY REPORT\n"
            f"Modality: {phen['img_modality']}\n"
            f"Patient: {pname} (ID: {pid}) Date: {img_date}\n"
            f"Findings: {phen['img_finding']}\n"
            f"Summary: Imaging profile for {phen['condition']}."
        )
        (files_dir / f"{img_id}.txt").write_text(img_txt, encoding="utf-8")

        img_rec = {
            "record_id": img_id,
            "patient_id": pid,
            "patient_name": pname,
            "split": split,
            "category": phen["category"],
            "phenotype_id": phen["phenotype_id"],
            "condition": phen["condition"],
            "modality": "diagnostic_image",
            "img_style": phen["img_style"],
            "record_date": img_date,
            "noise_tier": "clean",
            "confidence_score": round(rng.uniform(0.84, 0.95), 4),
            "file_path": str(diag_img_path),
            "extracted_text": img_txt,
            "full_text": img_txt,
            "clinical_impression": phen["img_finding"],
            "clinical_summary": phen["img_finding"],
        }
        records.append(img_rec)

        # Multi-variant independent queries for Validation (72) and Test (144 per seed)
        lead_drug = phen["rx_drugs"][0][0].lower()
        abn_lab = next((t.lower() for t, _, _, _, fl in jittered_vals if fl in ("HIGH", "LOW")), phen["lab_values"][0][0].lower())
        tri_variants = [
            phen["tri_paraphrase"],
            f"{phen['condition'].lower()} {lead_drug} {abn_lab} {phen['img_modality'].lower()}",
        ]
        dual_variants = [
            phen["dual_paraphrase"],
            f"{lead_drug} prescription and abnormal {abn_lab} {phen['lab_panel'].lower()}",
        ]

        if split == "val":
            val_queries.append({
                "query_id": f"VAL-TRI-{len(val_queries)+1:02d}",
                "query": tri_variants[1],
                "query_type": "tri_modal",
                "phenotype_id": phen["phenotype_id"],
                "category": phen["category"],
                "relevant_ids": [rx_id, lab_id, img_id],
            })
            if len(val_queries) < 72:
                val_queries.append({
                    "query_id": f"VAL-DUAL-{len(val_queries)+1:02d}",
                    "query": dual_variants[1],
                    "query_type": "dual_targeted",
                    "phenotype_id": phen["phenotype_id"],
                    "category": phen["category"],
                    "relevant_ids": [rx_id, lab_id],
                })
        elif split == "test":
            test_queries.append({
                "query_id": f"TEST-TRI-{p_idx:03d}",
                "query": rng.choice(tri_variants),
                "query_type": "tri_modal",
                "phenotype_id": phen["phenotype_id"],
                "category": phen["category"],
                "relevant_ids": [rx_id, lab_id, img_id],
            })
            test_queries.append({
                "query_id": f"TEST-DUAL-{p_idx:03d}",
                "query": rng.choice(dual_variants),
                "query_type": "dual_targeted",
                "phenotype_id": phen["phenotype_id"],
                "category": phen["category"],
                "relevant_ids": [rx_id, lab_id],
            })
            test_queries.append({
                "query_id": f"TEST-NOISY-{p_idx:03d}",
                "query": phen["noisy_query"],
                "query_type": "noisy_abbreviated",
                "phenotype_id": phen["phenotype_id"],
                "category": phen["category"],
                "relevant_ids": [rx_id, lab_id, img_id],
            })

    manifest = {
        "seed": seed,
        "total_patients": len(patient_specs),
        "total_records": len(records),
        "specialties": len({p["category"] for p in CLINICAL_PHENOTYPES}),
        "phenotypes": len(CLINICAL_PHENOTYPES),
        "splits": {
            "train": sum(1 for r in records if r["split"] == "train"),
            "val": sum(1 for r in records if r["split"] == "val"),
            "test": sum(1 for r in records if r["split"] == "test"),
        },
        "records": records,
        "val_queries": val_queries[:72],
        "test_queries": test_queries[:144],
    }

    manifest_path = output_dir / "expanded_cohort_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main():
    parser = argparse.ArgumentParser(description="Generate reproducible tri-modal synthetic benchmark cohort.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for patient, scan noise, and split assignment.")
    parser.add_argument("--output-dir", type=Path, default=BENCHMARK_COHORT_DIR, help="Output directory for generated cohort files.")
    args = parser.parse_args()

    m = generate_expanded_benchmark_cohort(seed=args.seed, output_dir=args.output_dir)
    print(
        f"Generated {m['total_records']} records ({m['total_patients']} patients, "
        f"{m['specialties']} specialties, {m['phenotypes']} phenotypes) | "
        f"Splits={m['splits']} | Val queries={len(m['val_queries'])} | Test queries={len(m['test_queries'])}"
    )


if __name__ == "__main__":
    main()
