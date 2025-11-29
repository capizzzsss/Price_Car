import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
import joblib
import sklearn

INPUT_CSV = "CarPrice_Assignment.csv"
OUTPUT_MODEL = "model_car_price.pkl"
RANDOM_STATE = 42

# 1) Load dataset (robust)
df = pd.read_csv(INPUT_CSV)

# ensure CarName is string
df["CarName"] = df["CarName"].astype(str)

# 2) Extract brand and model safely
df["CarBrand"] = df["CarName"].apply(lambda s: s.split()[0].title() if isinstance(s, str) and s.strip() != "" else "Unknown")
df["CarModel"] = df["CarName"].apply(lambda s: " ".join(s.split()[1:]).title() if isinstance(s, str) and len(s.split())>1 else "Unknown")

# 3) Select features (simple and effective)
FEATURES = [
    "CarBrand",       # categorical
    "wheelbase",
    "carlength",
    "carwidth",
    "curbweight",
    "enginesize",
    "horsepower"
]
TARGET = "price"

# Drop rows missing target or required numeric features
df = df.dropna(subset=[TARGET])
df = df.dropna(subset=[c for c in FEATURES if c not in ["CarBrand"]])

X = df[FEATURES]
y = df[TARGET].astype(float)

# 4) OneHotEncoder kwargs depending on sklearn version
ohe_kwargs = {}
try:
    import sklearn
    ver = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    if ver >= (1, 4):
        ohe_kwargs["sparse_output"] = False
    else:
        ohe_kwargs["sparse"] = False
except Exception:
    # fallback
    ohe_kwargs["sparse_output"] = False

ohe = OneHotEncoder(handle_unknown="ignore", **ohe_kwargs)

# 5) ColumnTransformer + Pipeline
categorical_cols = ["CarBrand"]
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", ohe, categorical_cols)
    ],
    remainder="passthrough"
)

pipe = Pipeline([
    ("preproc", preprocessor),
    ("rf", RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1))
])

# 6) Train/test split and fit
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)
pipe.fit(X_train, y_train)

# 7) Save pipeline
joblib.dump(pipe, OUTPUT_MODEL)
print(f"Model trained and saved to {OUTPUT_MODEL}")

# 8) Optional: quick eval printed
from sklearn.metrics import r2_score, mean_squared_error
pred = pipe.predict(X_test)
print("R2 (test):", r2_score(y_test, pred))
print("RMSE (test):", mean_squared_error(y_test, pred, squared=False))
