"""
Expanded Multimodal Benchmark Cohort Generator (60 Patients / 180 Records).

Generates a patient-disjoint Train / Validation / Test benchmark across 6 medical
specialties and 24 distinct clinical phenotypes:
  - Train split: 24 patients (72 records) for cross-modal alignment & vocab fitting
  - Val split:   12 patients (36 records) + 18 validation queries for hyperparameter tuning
  - Test split:  24 patients (72 records) + 60 independent held-out evaluation queries

Includes realistic visual degradations (skew, Gaussian blur/noise, ink fading),
three hospital lab-report layouts, simulated OCR character-confusion noise tied
to calibrated OCR confidence scores, and morphologically distinct radiographs /
ultrasound images so pure visual-only retrieval can be honestly evaluated.
"""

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
    else:
        draw.rectangle([(16, 16), (w - 16, 720)], outline=(90, 90, 95), width=2)
        draw.text((30, 30), f"BIOCHEMISTRY & HEMATOLOGY REPORT ({phen['lab_panel']})", fill=(20, 20, 20), font=f_b)
        draw.text((30, 56), f"Chart: {pid} / {pname} / {rdate}", fill=(60, 60, 60), font=f_reg)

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

        # Multiplicative ultrasound speckle inside fan
        speckle = np_rng.gamma(shape=14.0, scale=1.0 / 14.0, size=(S, S)).astype(np.float32)
        canvas[sector] *= speckle[sector]
        arr = np.clip(canvas, 0, 255).astype(np.uint8)

    Image.fromarray(arr, mode="L").save(path)


def generate_expanded_benchmark_cohort(seed: int = 42, output_dir: Path = BENCHMARK_COHORT_DIR) -> Dict[str, Any]:
    """
    Generates 60 synthetic patients (180 tri-modal records) across 6 specialties and
    24 clinical phenotypes, partitioned into patient-disjoint Train (24), Val (12),
    and Test (24) splits with independent evaluation queries.
    """
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    files_dir = output_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)

    # Group phenotypes by specialty (4 per specialty)
    by_spec: Dict[str, List[Dict[str, Any]]] = {}
    for ph in CLINICAL_PHENOTYPES:
        by_spec.setdefault(ph["category"], []).append(ph)

    # For each specialty (10 patients total: 4 train, 2 val, 4 test)
    # Train and Test each cover all 4 distinct phenotypes per specialty!
    patient_specs: List[Tuple[str, Dict[str, Any], int]] = []
    for spec, phs in by_spec.items():
        shuffled = list(phs)
        rng.shuffle(shuffled)
        for i, ph in enumerate(shuffled):
            patient_specs.append(("train", ph, i))
        for i in range(2):
            patient_specs.append(("val", shuffled[i], i))
        shuffled_test = list(phs)
        rng.shuffle(shuffled_test)
        for i, ph in enumerate(shuffled_test):
            patient_specs.append(("test", ph, i))

    records: List[Dict[str, Any]] = []
    val_queries: List[Dict[str, Any]] = []
    test_queries: List[Dict[str, Any]] = []

    noise_tiers = ["clean", "clean", "moderate", "degraded"]

    for p_idx, (split, phen, _) in enumerate(patient_specs, start=1):
        pid = f"PID-{phen['category'][:4].upper()}-{split[0].upper()}{p_idx:03d}"
        pname = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        doctor = rng.choice(DOCTORS)
        month = rng.randint(1, 11)
        day = rng.randint(1, 27)
        rx_date = f"2026-{month:02d}-{day:02d}"
        lab_date = f"2026-{month:02d}-{max(1, day - 1):02d}"
        img_date = f"2026-{month:02d}-{max(1, day - 1):02d}"

        # Assign OCR/scan quality tiers per modality
        rx_tier = rng.choice(noise_tiers)
        lab_tier = rng.choice(noise_tiers)
        layout_idx = p_idx % 3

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

        # Independent queries for Validation (18) and Test (60)
        if split == "val":
            val_queries.append({
                "query_id": f"VAL-TRI-{len(val_queries)+1:02d}",
                "query": phen["tri_paraphrase"],
                "query_type": "tri_modal",
                "phenotype_id": phen["phenotype_id"],
                "category": phen["category"],
                "relevant_ids": [rx_id, lab_id, img_id],
            })
            if len(val_queries) < 18:
                val_queries.append({
                    "query_id": f"VAL-DUAL-{len(val_queries)+1:02d}",
                    "query": phen["dual_paraphrase"],
                    "query_type": "dual_targeted",
                    "phenotype_id": phen["phenotype_id"],
                    "category": phen["category"],
                    "relevant_ids": [rx_id, lab_id],
                })
        elif split == "test":
            test_queries.append({
                "query_id": f"TEST-TRI-{p_idx:02d}",
                "query": phen["tri_paraphrase"],
                "query_type": "tri_modal",
                "phenotype_id": phen["phenotype_id"],
                "category": phen["category"],
                "relevant_ids": [rx_id, lab_id, img_id],
            })
            if sum(1 for q in test_queries if q["query_type"] == "dual_targeted") < 18:
                test_queries.append({
                    "query_id": f"TEST-DUAL-{p_idx:02d}",
                    "query": phen["dual_paraphrase"],
                    "query_type": "dual_targeted",
                    "phenotype_id": phen["phenotype_id"],
                    "category": phen["category"],
                    "relevant_ids": [rx_id, lab_id],
                })
            if sum(1 for q in test_queries if q["query_type"] == "noisy_abbreviated") < 18:
                test_queries.append({
                    "query_id": f"TEST-NOISY-{p_idx:02d}",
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
        "splits": {
            "train": sum(1 for r in records if r["split"] == "train"),
            "val": sum(1 for r in records if r["split"] == "val"),
            "test": sum(1 for r in records if r["split"] == "test"),
        },
        "records": records,
        "val_queries": val_queries[:18],
        "test_queries": test_queries[:60],
    }

    manifest_path = output_dir / "expanded_cohort_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


if __name__ == "__main__":
    m = generate_expanded_benchmark_cohort(seed=42)
    print(
        f"Generated {m['total_records']} records ({m['total_patients']} patients) | "
        f"Splits={m['splits']} | Val queries={len(m['val_queries'])} | Test queries={len(m['test_queries'])}"
    )
