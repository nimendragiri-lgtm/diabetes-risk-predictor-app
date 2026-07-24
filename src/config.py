"""Central configuration for the diabetes risk predictor project."""
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

DATA_PATH = os.path.join(DATA_DIR, "diabetes.csv")

RF_MODEL_PATH = os.path.join(MODELS_DIR, "rf_model.pkl")
LR_MODEL_PATH = os.path.join(MODELS_DIR, "lr_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
IMPUTE_VALUES_PATH = os.path.join(MODELS_DIR, "impute_values.pkl")
COMPARISON_PATH = os.path.join(REPORTS_DIR, "model_comparison.csv")

FEATURE_COLS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]

# Columns where a recorded 0 is biologically impossible and really means "missing"
ZERO_INVALID_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

TARGET_COL = "Outcome"

TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5

RF_PARAMS = dict(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced")
LR_PARAMS = dict(random_state=RANDOM_STATE, max_iter=1000)

INT_PALETTE = {0: "#2ECC71", 1: "#E74C3C"}
STR_PALETTE = {"0": "#2ECC71", "1": "#E74C3C"}

for _d in (DATA_DIR, MODELS_DIR, PLOTS_DIR, REPORTS_DIR):
    os.makedirs(_d, exist_ok=True)
