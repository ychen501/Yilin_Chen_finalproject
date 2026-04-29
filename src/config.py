# project configuration
DATA_DIR = "../data"
RESULTS_DIR = "../results"

# data sources configuration
CRAIGSLIST_CSV = "../data/vehicles.csv"
EPA_CSV = "../data/vehicles_epa.csv"
NHTSA_CSV = "../data/nhtsa_models.csv"

NHTSA_BASE_URL = "https://vpic.nhtsa.dot.gov/api"
NHTSA_MODELS_ENDPOINT = "/vehicles/GetModelsForMake/{make}?format=json"

NHTSA_MAKES = [
    "Toyota", "Honda", "Ford", "Chevrolet", "Nissan",
    "BMW", "Mercedes-Benz", "Audi", "Hyundai", "Kia",
    "Volkswagen", "Subaru", "Mazda", "Jeep", "Lexus",
]

# columns to keep
CRAIGSLIST_KEEP_COLS = [
    "price", "year", "manufacturer", "model",
    "odometer", "fuel", "transmission", "drive",
    "type", "state",
]
EPA_KEEP_COLS = ["make", "model", "year", "comb08", "VClass", "fuelType"]

# data cleaning thresholds
MIN_PRICE = 500
MAX_PRICE = 100_000
MIN_YEAR = 1990
MAX_YEAR = 2022
MAX_ODOMETER = 400_000
SAMPLE_SIZE = 20_000

# API
API_SLEEP = 0.5

# model
RANDOM_STATE = 42
TEST_SIZE = 0.2
RF_N_ESTIMATORS = 100

# model artifact filenames
LR_MODEL_FILE = "lr_model.joblib"
RF_MODEL_FILE = "rf_model.joblib"
FEATURE_NAMES_FILE = "feature_names.joblib"
FEATURE_IMPORTANCE_PLOT = "07_feature_importance.png"

# merged dataset path
MERGED_CSV = "../data/merged_cars.csv"

# Google Drive shareable links for evaluation pipeline.
# Set these after uploading the trained model and merged data to Drive.
MODEL_DRIVE_URL = "https://drive.google.com/file/d/1SIKytSVLzLa-QmMHxc11iBcRegiMpYX-/view?usp=drive_link"
DATA_DRIVE_URL = "https://drive.google.com/file/d/1zHl63ht-OiqDYMiMQMRiFWIpYR6UxZX_/view?usp=drive_link"
