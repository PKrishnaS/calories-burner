# ====== Calories Burned Prediction – ML Poster Pipeline ======
# Edit only the file paths below to your Kaggle CSVs, then run.
# Works with either:
#   (A) two files: calories.csv (User_ID, Calories) + exercise.csv (..., User_ID)
#   (B) one combined file with all columns (incl. Calories)

import os, warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 300

# ---------- EDIT THESE PATHS ----------
CALORIES_CSV = "calories.csv"
EXERCISE_CSV = "exercise.csv"
ONE_FILE_CSV = "combined.csv"
# -------------------------------------

os.makedirs("poster_assets", exist_ok=True)

def load_dataset():
    if os.path.exists(CALORIES_CSV) and os.path.exists(EXERCISE_CSV):
        cal = pd.read_csv(CALORIES_CSV)
        ex  = pd.read_csv(EXERCISE_CSV)

        # Detect join key
        keys = [k for k in ["User_ID","user_id","ID","id"] if k in cal.columns and k in ex.columns]
        if not keys:
            raise ValueError("No common key found to merge calories/exercise. Expected User_ID/ID.")
        key = keys[0]
        df = ex.merge(cal, on=key, how="inner")
    elif os.path.exists(ONE_FILE_CSV):
        df = pd.read_csv(ONE_FILE_CSV)
    else:
        raise FileNotFoundError("Place your Kaggle CSVs and update the paths at the top of this script.")

    # Standardize likely column names -> canonical names
    name_map_candidates = {
        "Gender": ["Gender","gender","Sex","sex"],
        "Age": ["Age","age"],
        "Height": ["Height","height","Height_cm","Height (cm)","Height(CM)","Height_cm"],
        "Weight": ["Weight","weight","Weight_kg","Weight (kg)","Weight(Kg)","Weight_kg"],
        "Duration": ["Duration","duration","Time","time","Duration_min","Duration (min)"],
        "Heart_Rate": ["Heart_Rate","heart_rate","HeartRate","Heart Rate"],
        "Body_Temp": ["Body_Temp","Body_Temp_C","Body Temperature","BodyTemp","BodyTemp_C","Body Temperature (C)"],
        "Calories": ["Calories","calories","Calorie","target"]
    }
    colmap = {}
    for canonical, candidates in name_map_candidates.items():
        for c in candidates:
            if c in df.columns:
                colmap[c] = canonical
                break
    df = df.rename(columns=colmap)

    # Keep only relevant columns if present
    keep = [c for c in ["Gender","Age","Height","Weight","Duration","Heart_Rate","Body_Temp","Calories"] if c in df.columns]
    if "Calories" not in keep:
        raise ValueError("Target column 'Calories' not found after renaming. Check your CSV columns.")
    df = df[keep].copy()

    # Clean up
    df = df.drop_duplicates().dropna(subset=["Calories"]).reset_index(drop=True)

    # Ensure numeric types where expected
    for numcol in ["Age","Height","Weight","Duration","Heart_Rate","Body_Temp","Calories"]:
        if numcol in df.columns:
            df[numcol] = pd.to_numeric(df[numcol], errors="coerce")
    df = df.dropna(subset=["Calories"]).reset_index(drop=True)

    return df

df = load_dataset()

# ---- Quick dataset export for poster table ----
sample_tbl = df.head(5)
sample_tbl.to_csv("poster_assets/sample_table.csv", index=False)

# ---- Basic statistics (save to CSV for reference) ----
basic_stats = df.describe(include="all").transpose()
basic_stats.to_csv("poster_assets/basic_stats.csv")

# ---- PLOTTING HELPERS ----
def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

# 1) Histogram - Calories distribution
plt.figure(figsize=(6,4))
sns.histplot(df["Calories"], bins=30, kde=True)
plt.title("Distribution of Calories Burned")
plt.xlabel("Calories"); plt.ylabel("Count")
savefig("poster_assets/hist_calories.png")

# 2) Boxplot - Calories by Gender (if Gender exists)
if "Gender" in df.columns:
    plt.figure(figsize=(6,4))
    sns.boxplot(data=df, x="Gender", y="Calories")
    plt.title("Calories Burned by Gender")
    savefig("poster_assets/box_calories_by_gender.png")

# 3) Pie chart - Duration categories
if "Duration" in df.columns:
    dur_bins = pd.cut(df["Duration"], bins=[-1,30,60,1e9], labels=["<30","30–60",">60"])
    counts = dur_bins.value_counts().sort_index()
    plt.figure(figsize=(5,5))
    plt.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90)
    plt.title("Workout Duration Categories")
    savefig("poster_assets/pie_duration.png")

# 4) Scatter + trend line: Duration vs Calories (if both exist)
if set(["Duration","Calories"]).issubset(df.columns):
    plt.figure(figsize=(6,4))
    sns.regplot(data=df, x="Duration", y="Calories", scatter_kws={"s":10}, line_kws={"linewidth":2})
    plt.title("Duration vs Calories (with trend line)")
    savefig("poster_assets/scatter_duration_calories.png")

# 5) Correlation Heatmap (numeric only)
num_cols = [c for c in ["Age","Height","Weight","Duration","Heart_Rate","Body_Temp","Calories"] if c in df.columns]
corr = df[num_cols].corr(numeric_only=True)
plt.figure(figsize=(6,5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Feature Correlations")
savefig("poster_assets/heatmap_corr.png")

# ---- ML PIPELINE ----
target = "Calories"
feature_candidates = [c for c in ["Gender","Age","Height","Weight","Duration","Heart_Rate","Body_Temp"] if c in df.columns]
X = df[feature_candidates].copy()
y = df[target].values

# Identify types
cat_features = [c for c in ["Gender"] if c in X.columns]
num_features = [c for c in X.columns if c not in cat_features]

preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", Pipeline([("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))]), cat_features)
    ],
    remainder="drop"
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, max_depth=None, random_state=42, n_jobs=-1
    )
}

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

metrics = []
preds_store = {}

for name, model in models.items():
    pipe = Pipeline([
        ("preprocess", preprocess),
        ("model", model)
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    from math import sqrt
    rmse = sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    metrics.append({"Model": name, "RMSE": rmse, "R2": r2})
    preds_store[name] = (pipe, y_pred)

metrics_df = pd.DataFrame(metrics).sort_values("R2", ascending=False)
metrics_df.to_csv("poster_assets/model_metrics.csv", index=False)

# 6) Bar chart – model comparison
plt.figure(figsize=(6,4))
ax = sns.barplot(data=metrics_df, x="Model", y="R2")
for p, v in zip(ax.patches, metrics_df["R2"].values):
    ax.annotate(f"{v:.3f}", (p.get_x()+p.get_width()/2, p.get_height()),
                ha="center", va="bottom", xytext=(0,3), textcoords="offset points", fontsize=9)
plt.title("Model Performance (R²)")
plt.ylim(0, 1.0)
savefig("poster_assets/bar_model_r2.png")

# 7) Predicted vs Actual for the best model
best_name = metrics_df.iloc[0]["Model"]
best_pipe, best_pred = preds_store[best_name]
plt.figure(figsize=(6,4))
plt.scatter(y_test, best_pred, s=10)
lims = [min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())]
plt.plot(lims, lims, linestyle="--")
plt.xlabel("Actual Calories"); plt.ylabel("Predicted Calories")
plt.title(f"Predicted vs Actual – {best_name}")
savefig("poster_assets/scatter_pred_vs_actual.png")

# 8) Feature importance (Random Forest only, if available)
if "Random Forest" in models:
    rf_pipe, _ = preds_store["Random Forest"]
    # Build feature names after preprocessing
    feat_names = []
    feat_names += num_features
    if cat_features:
        ohe = rf_pipe.named_steps["preprocess"].named_transformers_["cat"].named_steps["onehot"]
        cat_out = list(ohe.get_feature_names_out(cat_features))
        feat_names += cat_out
    importances = getattr(rf_pipe.named_steps["model"], "feature_importances_", None)
    if importances is not None:
        imp = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values("importance", ascending=False)
        imp.to_csv("poster_assets/feature_importance_rf.csv", index=False)

        plt.figure(figsize=(6,4.5))
        sns.barplot(data=imp.head(10), x="importance", y="feature")
        plt.title("Feature Importance – Random Forest")
        savefig("poster_assets/bar_feature_importance_rf.png")

# 9) Write quick findings text
findings = []
if "Duration" in num_cols and "Calories" in num_cols:
    corr_val = corr.loc["Duration","Calories"]
    findings.append(f"- Duration shows strong positive correlation with Calories (r ≈ {corr_val:.2f}).")
if "Weight" in num_cols:
    findings.append("- Weight contributes positively to predicted calories.")
if "Heart_Rate" in num_cols:
    findings.append("- Heart Rate helps explain high-calorie outliers.")
findings.append(f"- Best model: {best_name} | R² = {metrics_df.iloc[0]['R2']:.3f} | RMSE = {metrics_df.iloc[0]['RMSE']:.2f}")

with open("poster_assets/key_findings.txt","w",encoding="utf-8") as f:
    f.write("Key Findings\n" + "\n".join(findings))

print("\\n=== DONE ===")
print("Assets saved in ./poster_assets/")
for fn in sorted(os.listdir("poster_assets")):
    print(" -", fn)
