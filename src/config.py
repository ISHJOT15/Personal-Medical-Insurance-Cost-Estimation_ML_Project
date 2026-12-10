"""Central configuration, feature schemas, AHRQ codebooks, and path definitions."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MEPS_PUF_CODE = "HC-251"
MEPS_FILE_ID = "h251"
MEPS_DTA_ZIP_URL = "https://meps.ahrq.gov/mepsweb/data_files/pufs/h251/h251dta.zip"
MEPS_DETAIL_URL = "https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-251"
MEPS_ACCESS_DATE = "2026-12-08"

RAW_ZIP_PATH = RAW_DATA_DIR / "h251dta.zip"
RAW_DTA_PATH = RAW_DATA_DIR / "h251.dta"
CURATED_CSV_PATH = PROCESSED_DATA_DIR / "meps_2023_adults.csv"
COHORT_AUDIT_PATH = PROCESSED_DATA_DIR / "cohort_audit.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET_COL = "TOTEXP23"
WEIGHT_COL = "PERWT23F"
ID_COL = "DUPERSID"

# AHRQ MEPS special reserve codes indicating non-substantive / missing values.
# Note: FAMINC23 and POVLEV23 can hold legitimate negative business/farm income values,
# so for those two columns only explicit reserve codes {-1, -7, -8, -15} are masked.
AHRQ_RESERVE_CODES = (-1, -7, -8, -15)

# Explicit leakage & out-of-scope column groups documented for audit & unit testing.
LEAKAGE_EXCLUDED_COLS = [
    "TOTPRV23",
    "TOTSLF23",
    "TOTMCR23",
    "TOTMCD23",
    "OBTOTV23",
    "OPTOTV23",
    "ERTOT23",
    "IPDIS23",
    "IPNGTD23",
    "RXTOT23",
    "DVTOT23",
    "HHTOTD23",
    "OBVEXP23",
    "IPDEXP23",
    "RXEXP23",
    "ERTEXP23",
    "ADILCR42",
    "ADRTCR42",
    "ADHECR42",
    "ADSPCL42",
]

CONTINUOUS_COLS = [
    "AGE23X",
    "FAMSZEYR",
    "FAMINC23",
    "POVLEV23",
]

ORDINAL_COLS = [
    "RTHLTH31",
    "MNHLTH31",
]

CATEGORICAL_COLS = [
    "SEX",
    "RACETHX",
    "REGION23",
    "MARRY23X",
    "HIDEG",
    "POVCAT23",
    "EMPST31",
    "INSCOV23",
    "OFTSMK53",
]

COVERAGE_BINARY_COLS = [
    "PRVEV23",
    "MCREV23",
    "MCDEV23",
    "UNINS23",
]

LIFESTYLE_BINARY_COLS = [
    "PHYEXE53",
]

LIMITATION_BINARY_COLS = [
    "WLKLIM31",
    "ADLHLP31",
    "IADLHP31",
    "ACTLIM31",
    "COGLIM31",
    "ANYLMI23",
    "DFHEAR42",
    "DFSEE42",
    "DFCOG42",
    "DFWLKC42",
    "DFDRSB42",
    "DFERND42",
]

CHRONIC_BINARY_COLS = [
    "HIBPDX",
    "CHOLDX",
    "DIABDX_M18",
    "CHDDX",
    "ANGIDX",
    "MIDX",
    "OHRTDX",
    "STRKDX",
    "EMPHDX",
    "CHBRON31",
    "CANCERDX",
    "ARTHDX",
    "ASTHDX",
]

ALL_BINARY_YN_COLS = (
    COVERAGE_BINARY_COLS
    + LIFESTYLE_BINARY_COLS
    + LIMITATION_BINARY_COLS
    + CHRONIC_BINARY_COLS
)

RAW_FEATURE_COLS = CONTINUOUS_COLS + ORDINAL_COLS + CATEGORICAL_COLS + ALL_BINARY_YN_COLS

# Human-readable labels directly verified from AHRQ MEPS HC-251 Stata value labels.
VALUE_LABELS = {
    "SEX": {1: "Male", 2: "Female"},
    "RACETHX": {
        1: "Hispanic",
        2: "Non-Hispanic White",
        3: "Non-Hispanic Black",
        4: "Non-Hispanic Asian",
        5: "Non-Hispanic Other/Multiple",
    },
    "REGION23": {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"},
    "MARRY23X": {
        1: "Married",
        2: "Widowed",
        3: "Divorced",
        4: "Separated",
        5: "Never Married",
    },
    "HIDEG": {
        1: "No Degree",
        2: "GED",
        3: "High School Diploma",
        4: "Bachelor's Degree",
        5: "Master's Degree",
        6: "Doctorate Degree",
        7: "Other Degree",
    },
    "POVCAT23": {
        1: "Poor / Negative",
        2: "Near Poor",
        3: "Low Income",
        4: "Middle Income",
        5: "High Income",
    },
    "EMPST31": {
        1: "Employed (Round 3/1)",
        2: "Job to Return To",
        3: "Employed in Ref Period",
        4: "Not Employed",
    },
    "INSCOV23": {
        1: "Any Private Insurance",
        2: "Public Insurance Only",
        3: "Uninsured",
    },
    "OFTSMK53": {
        1: "Smoke Every Day",
        2: "Smoke Some Days",
        3: "Do Not Smoke",
    },
    "RTHLTH31": {
        1: "1 - Excellent",
        2: "2 - Very Good",
        3: "3 - Good",
        4: "4 - Fair",
        5: "5 - Poor",
    },
    "MNHLTH31": {
        1: "1 - Excellent",
        2: "2 - Very Good",
        3: "3 - Good",
        4: "4 - Fair",
        5: "5 - Poor",
    },
}

FEATURE_DISPLAY_NAMES = {
    "AGE23X": "Age (years)",
    "SEX": "Sex",
    "RACETHX": "Race / Ethnicity",
    "REGION23": "US Census Region",
    "MARRY23X": "Marital Status",
    "HIDEG": "Highest Education",
    "FAMSZEYR": "Family Size",
    "FAMINC23": "Family Income (USD)",
    "POVLEV23": "Income (% of Poverty Line)",
    "POVCAT23": "Poverty Tier",
    "EMPST31": "Employment Status (R3/1)",
    "INSCOV23": "Insurance Coverage Regime",
    "PRVEV23": "Any Private Insurance",
    "MCREV23": "Any Medicare Coverage",
    "MCDEV23": "Any Medicaid Coverage",
    "UNINS23": "Uninsured All Year",
    "OFTSMK53": "Smoking Frequency",
    "PHYEXE53": "Regular Exercise (5x/wk)",
    "RTHLTH31": "Perceived Physical Health (1-5)",
    "MNHLTH31": "Perceived Mental Health (1-5)",
    "WLKLIM31": "Physical Functioning Limitation",
    "ADLHLP31": "ADL Assistance Needed",
    "IADLHP31": "IADL Assistance Needed",
    "ACTLIM31": "Work/Housework Limitation",
    "COGLIM31": "Cognitive Limitation",
    "ANYLMI23": "Any Functional Limitation",
    "DFHEAR42": "Serious Hearing Difficulty",
    "DFSEE42": "Serious Vision Difficulty",
    "DFCOG42": "Serious Cognitive Difficulty",
    "DFWLKC42": "Difficulty Walking/Stairs",
    "DFDRSB42": "Difficulty Dressing/Bathing",
    "DFERND42": "Difficulty Doing Errands",
    "HIBPDX": "Hypertension (High BP)",
    "CHOLDX": "High Cholesterol",
    "DIABDX_M18": "Diabetes",
    "CHDDX": "Coronary Heart Disease",
    "ANGIDX": "Angina",
    "MIDX": "History of Heart Attack (MI)",
    "OHRTDX": "Other Heart Disease",
    "STRKDX": "Stroke",
    "EMPHDX": "Emphysema",
    "CHBRON31": "Chronic Bronchitis",
    "CANCERDX": "Cancer Diagnosis",
    "ARTHDX": "Arthritis",
    "ASTHDX": "Asthma",
}


def get_feature_domain(col: str) -> str:
    """Map raw MEPS variable name to its clinical/socioeconomic domain group."""
    if col in {"AGE23X", "SEX", "RACETHX", "REGION23", "MARRY23X", "HIDEG", "FAMSZEYR"}:
        return "Demographics & Household"
    if col in {"FAMINC23", "POVLEV23", "POVCAT23", "EMPST31"}:
        return "Socioeconomic & Employment"
    if col in {"INSCOV23"} or col in COVERAGE_BINARY_COLS:
        return "Insurance Coverage"
    if col in {"OFTSMK53", "PHYEXE53", "RTHLTH31", "MNHLTH31"}:
        return "Lifestyle & Baseline Health"
    if col in LIMITATION_BINARY_COLS:
        return "Functional & Sensory Limitations"
    if col in CHRONIC_BINARY_COLS:
        return "Diagnosed Chronic Conditions"
    return "Other"


def get_feature_type(col: str) -> str:
    """Return statistical data type classification for a raw MEPS predictor."""
    if col in CONTINUOUS_COLS:
        return "Continuous (Numeric)"
    if col in ORDINAL_COLS:
        return "Ordinal (1-5 Scale)"
    if col in CATEGORICAL_COLS:
        return "Nominal Categorical"
    if col in ALL_BINARY_YN_COLS:
        return "Binary Indicator (0/1)"
    return "Unknown"
