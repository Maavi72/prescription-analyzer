# prescription.py
from __future__ import annotations
import base64
import os
import glob
import shutil
from itertools import combinations
from typing import List, Dict, Tuple
from datetime import datetime

import pandas as pd
import streamlit as st
from rapidfuzz import process, fuzz
import httpx

from langchain.chains import TransformChain
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain import globals
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field

# ---------------------------
# CONFIG / KEYS
# ---------------------------
try:
    # create medical_prescription_parser/keys.py with GROQ_API_KEY variable
    from keys import GROQ_API_KEY
    os.environ["GROQ_API_KEY"] = GROQ_API_KEY
except Exception:
    if "GROQ_API_KEY" not in os.environ:
        raise RuntimeError("GROQ_API_KEY not found. Create keys.py or set environment variable.")

globals.set_debug(False)

GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"  # vision-capable

st.set_page_config(page_title="Prescription Parser + DDI Checker", layout="wide")

# ---------------------------
# SCHEMA (pydantic) used by JSON parser
# ---------------------------
class MedicationItem(BaseModel):
    name: str
    dosage: str
    frequency: str
    duration: str

class PrescriptionInformations(BaseModel):
    patient_name: str = Field(description="Patient's name")
    patient_age: int = Field(description="Patient's age")
    patient_gender: str = Field(description="Patient's gender")
    doctor_name: str = Field(description="Doctor's name")
    doctor_license: str = Field(description="Doctor's license number")
    prescription_date: datetime = Field(description="Date of the prescription")
    medications: List[MedicationItem] = []
    additional_notes: str = Field(description="Additional notes or instructions")

# ---------------------------
# IMAGE -> base64 loader (for model)
# ---------------------------
def load_images(inputs: dict) -> dict:
    image_paths = inputs["image_paths"]
    def encode_image(image_path: str) -> str:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    images_base64 = [encode_image(p) for p in image_paths]
    return {"images": images_base64}

load_images_chain = TransformChain(
    input_variables=["image_paths"],
    output_variables=["images"],
    transform=load_images,
)

# ---------------------------
# LLM prompt and call (Groq)
# ---------------------------
def _default_transcription_prompt(format_instructions: str) -> str:
    # keep concise; parser will enforce JSON schema
    return f"""
You are an expert medical transcriptionist. Extract prescription fields and medications as JSON that follow the format instructions below.
Do NOT invent values. If a field is not legible, return an empty string or empty list.
Format instructions:
{format_instructions}
Return only JSON.
""".strip()

def image_model(images_b64: List[str], prompt_text: str) -> str:
    # Build image parts compatible with Groq message format
    image_parts = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}} for img in images_b64]

    llm = ChatGroq(model=GROQ_VISION_MODEL, temperature=0.0, max_retries=2)

    # send prompt + images as a single human message content array (LangChain Groq style)
    msg = llm.invoke(
        [
            HumanMessage(
                content=[
                    {"type": "text", "text": prompt_text},
                    *image_parts
                ]
            )
        ]
    )
    # msg.content is expected to contain the model response (string)
    return msg.content

parser = None  # will set inside main

def get_prescription_informations(image_paths: List[str]) -> dict:
    images_result = load_images_chain.invoke({"image_paths": image_paths})
    images_b64 = images_result["images"]
    fmt = parser.get_format_instructions()
    vision_prompt = _default_transcription_prompt(fmt)
    raw = image_model(images_b64, vision_prompt)
    # parse JSON into pydantic model -> dict
    return parser.parse(raw)

# ---------------------------
# DDI loader (DDInter CSVs) - robust absolute path
# ---------------------------
# ddinter folder is expected one level up from this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DDINTER_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "ddinter_csv"))

DDI_COLUMNS_CANDIDATES = {
    "drug1": ["drug1_name", "drug1", "drugA", "Drug1_name", "Drug1"],
    "drug2": ["drug2_name", "drug2", "drugB", "Drug2_name", "Drug2"],
    "risk":  ["risk_level", "risk", "severity", "Risk_Level", "level"],
    "mech":  ["mechanism", "Mechanism", "mech"],
    "mgmt":  ["management", "recommendation", "Management", "advice"]
}

@st.cache_data(show_spinner=False)
def load_ddinter_tables() -> pd.DataFrame:
    if not os.path.isdir(DDINTER_DIR):
        # return empty DataFrame (app will warn)
        return pd.DataFrame()
    files = sorted(glob.glob(os.path.join(DDINTER_DIR, "*.csv")))
    if not files:
        return pd.DataFrame()
    frames = []
    for fp in files:
        try:
            df = pd.read_csv(fp)
        except UnicodeDecodeError:
            df = pd.read_csv(fp, encoding="latin-1")
        except Exception:
            continue
        frames.append(df)
    if not frames:
        return pd.DataFrame()

    raw = pd.concat(frames, ignore_index=True)

    def pick(col_group):
        for c in col_group:
            if c in raw.columns:
                return c
        return None

    c1 = pick(DDI_COLUMNS_CANDIDATES["drug1"])
    c2 = pick(DDI_COLUMNS_CANDIDATES["drug2"])
    cr = pick(DDI_COLUMNS_CANDIDATES["risk"])
    cm = pick(DDI_COLUMNS_CANDIDATES["mech"])
    cg = pick(DDI_COLUMNS_CANDIDATES["mgmt"])

    if not (c1 and c2):
        return pd.DataFrame()

    keep = [c for c in [c1, c2, cr, cm, cg] if c]
    df = raw[keep].copy()

    # normalize column names to canonical names
    new_cols = ["drug1_name", "drug2_name"]
    if cr: new_cols.append("risk_level")
    if cm: new_cols.append("mechanism")
    if cg: new_cols.append("management")
    df.columns = new_cols

    # normalize text values
    for col in ["drug1_name", "drug2_name"]:
        df[col] = df[col].astype(str).str.strip()

    # build lookup key and mirror
    df["_key"] = df["drug1_name"].str.lower().str.replace(r"[\s\-_/]", "", regex=True) + "|" + \
                df["drug2_name"].str.lower().str.replace(r"[\s\-_/]", "", regex=True)
    df_rev = df.copy()
    df_rev["_key"] = df["drug2_name"].str.lower().str.replace(r"[\s\-_/]", "", regex=True) + "|" + \
                     df["drug1_name"].str.lower().str.replace(r"[\s\-_/]", "", regex=True)
    all_df = pd.concat([df, df_rev], ignore_index=True)

    return all_df

DDI_TABLE = load_ddinter_tables()

@st.cache_data(show_spinner=False)
def all_known_drug_names() -> List[str]:
    if DDI_TABLE.empty:
        return []
    return pd.unique(pd.concat([DDI_TABLE["drug1_name"], DDI_TABLE["drug2_name"]], ignore_index=True)).tolist()

KNOWN_NAMES = all_known_drug_names()

# ---------------------------
# Matching & interaction check (fuzzy)
# ---------------------------
def _norm(s: str) -> str:
    return (s or "").lower().strip().replace("-", "").replace(" ", "").replace("_", "").replace("/", "")

def best_match(name: str) -> Tuple[str, float]:
    if not KNOWN_NAMES:
        return name, 0.0
    match, score, _ = process.extractOne(name, KNOWN_NAMES, scorer=fuzz.WRatio)
    return match or name, float(score or 0.0)

def find_ddi(drug_a: str, drug_b: str) -> Dict:
    if DDI_TABLE.empty:
        return {}
    key = f"{_norm(drug_a)}|{_norm(drug_b)}"
    rows = DDI_TABLE.loc[DDI_TABLE["_key"] == key]
    if rows.empty:
        return {}
    row = rows.iloc[0].to_dict()
    return {
        "drug1_name": row.get("drug1_name", ""),
        "drug2_name": row.get("drug2_name", ""),
        "risk_level": row.get("risk_level", ""),
        "mechanism": row.get("mechanism", ""),
        "management": row.get("management", "")
    }

def check_interactions(extracted_names: List[str], threshold: int = 85) -> pd.DataFrame:
    names = [n for n in { (x or "").strip(): None for x in extracted_names }.keys() if n]
    if len(names) < 2:
        return pd.DataFrame(columns=["drug_a_input","drug_b_input","drug_a_match","drug_b_match",
                                     "match_a_score","match_b_score","risk_level","mechanism","management","found"])
    mapping = {}
    for n in names:
        m, s = best_match(n)
        mapping[n] = (m, s)
    rows = []
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            a_in, b_in = names[i], names[j]
            a_match, a_score = mapping[a_in]
            b_match, b_score = mapping[b_in]
            info = {}
            # require minimum score threshold for matching to known name
            if a_score >= threshold and b_score >= threshold:
                info = find_ddi(a_match, b_match)
            found = bool(info)
            rows.append({
                "drug_a_input": a_in,
                "drug_b_input": b_in,
                "drug_a_match": a_match,
                "drug_b_match": b_match,
                "match_a_score": round(a_score,1),
                "match_b_score": round(b_score,1),
                "risk_level": info.get("risk_level","") if info else "",
                "mechanism": info.get("mechanism","") if info else "",
                "management": info.get("management","") if info else "",
                "found": found
            })
    df = pd.DataFrame(rows)
    severity_order = {"Contraindicated":0, "High":1, "Major":1, "Serious":1, "Moderate":2, "Monitor":3, "Minor":4, "Low":4, "":5}
    df["sev_rank"] = df["risk_level"].map(lambda x: severity_order.get(str(x).strip().title(), 10))
    df = df.sort_values(by=["found","sev_rank"], ascending=[False, True]).drop(columns=["sev_rank"])
    return df

# ---------------------------
# UI: main
# ---------------------------
def remove_temp_folder(path):
    if os.path.isfile(path) or os.path.islink(path):
        os.remove(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)

def render_colored_dataframe(df: pd.DataFrame):
    if df.empty:
        st.info("No interaction pairs to show.")
        return
    # build colored HTML rows
    def row_bg_color(risk):
        r = str(risk).lower()
        if "contra" in r or "high" in r or "serious" in r or "major" in r:
            return "background-color:#f8d7da;"  # red-ish
        if "moderate" in r:
            return "background-color:#fff3cd;"  # amber
        if r.strip() == "":
            return "background-color:#fff3cd;"  # unknown amber
        return "background-color:#d1e7dd;"      # green-ish

    styled = df.style.apply(lambda row: [row_bg_color(row["risk_level"])]*len(row), axis=1)
    st.write(styled.to_html(), unsafe_allow_html=True)

def main():
    st.title("Medical Prescription Parsing (Groq) + DDInter Checker")

    global parser
    parser = JsonOutputParser(pydantic_object=PrescriptionInformations)

    uploaded_file = st.file_uploader("Upload prescription image (png/jpg/jpeg)", type=["png","jpg","jpeg"])
    if not uploaded_file:
        st.info("Upload an image to extract prescription.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = uploaded_file.name.split(".")[0].replace(" ", "_")
    output_folder = os.path.join(".", f"Check_{filename}_{timestamp}")
    os.makedirs(output_folder, exist_ok=True)
    check_path = os.path.join(output_folder, uploaded_file.name)
    with open(check_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.expander("Prescription Image", expanded=False):
        st.image(check_path, caption="Uploaded Prescription", use_column_width=True)

    with st.spinner("Processing prescription (Groq OCR + parser)..."):
        try:
            final_result = get_prescription_informations([check_path])
        except Exception as e:
            st.error(f"Extraction failed: {e}")
            remove_temp_folder(output_folder)
            return

    # Display extracted info
    st.subheader("Extracted Prescription Information")
    if isinstance(final_result, dict):
        # convert additional_notes nicely
        add_notes = final_result.get("additional_notes", "")
        if isinstance(add_notes, list):
            add_notes = "\n".join(add_notes)
        final_result["additional_notes"] = add_notes

        info_rows = [(k, final_result.get(k, "")) for k in final_result if k != "medications"]
        info_df = pd.DataFrame(info_rows, columns=["Field","Value"])
        st.write(info_df.to_html(classes="custom-table", index=False, escape=False), unsafe_allow_html=True)
    else:
        st.error("Unexpected extraction output format from parser.")
        remove_temp_folder(output_folder)
        return

    # Medications section
    meds_list = []
    if final_result.get("medications"):
        st.subheader("Medications Found")
        meds_df = pd.DataFrame(final_result["medications"])
        # Some items may be pydantic models; normalize
        try:
            meds_df = meds_df.applymap(lambda x: x if not hasattr(x, '__dict__') else x.__dict__)
        except Exception:
            pass
        # show table
        st.write(meds_df.to_html(classes="custom-table", index=False, escape=False), unsafe_allow_html=True)
        # collect medicine names
        if "name" in meds_df.columns:
            meds_list = [str(x).strip() for x in meds_df["name"].tolist() if str(x).strip()]

    # Check interactions
    if len(meds_list) >= 2:
        st.subheader("Drug–Drug Interaction Check (DDInter)")
        use_threshold = st.slider("Fuzzy-match threshold (match confidence)", min_value=60, max_value=100, value=85)
        ddi_df = check_interactions(meds_list, threshold=use_threshold)
        if ddi_df.empty:
            st.info("No pairs to check / DDInter empty.")
        else:
            render_colored_dataframe(ddi_df)
            # show raw table also
            st.dataframe(ddi_df, use_container_width=True)
            if ddi_df["found"].any():
                high = ddi_df[ddi_df["risk_level"].str.lower().str.contains("high|serious|major|contra", na=False)]
                if not high.empty:
                    st.error("🚨 High-risk interactions detected. Consult a healthcare professional.")
            else:
                st.success("No known high-risk interactions found (unknown pairs shown as amber).")
    else:
        st.info("Need at least 2 medicines to check interactions.")

    # cleanup
    remove_temp_folder(output_folder)

if __name__ == "__main__":
    main()
