import pandas as pd
import statsmodels.api as sm
from scipy import stats


df = pd.read_csv(
    "data_id.csv",
    sep=";",
    decimal=","
)

X = df[
    [
        "study_hours_per_day",
        "social_media_hours",
        "netflix_hours",
        "attendance_percentage",
        "sleep_hours",
        "exercise_frequency",
    ]
]

y = df["exam_score"]

X = sm.add_constant(X)

model = sm.OLS(y, X).fit()


print("--- REGRESNÍ MODEL (Trénovací data) ---")
print(model.summary())
print(f"\nMean Squared Error (MSE): {model.mse_resid:.4f}")


print("\n--- PŘEDPOVĚĎ PRO NOVOU OBSERVACI ---")

X_new_data = {
    "study_hours_per_day": [1.6],
    "social_media_hours": [0.8],
    "netflix_hours": [3.2],
    "attendance_percentage": [63],
    "sleep_hours": [8],
    "exercise_frequency": [3],
}

X_new = pd.DataFrame(X_new_data)

X_new = sm.add_constant(X_new, has_constant='add')

X_new = X_new[model.model.exog_names]

predictions = model.get_prediction(X_new)
summary_frame = predictions.summary_frame(alpha=0.05)

Y_hat = summary_frame["mean"][0]
PI_lower = summary_frame["obs_ci_lower"][0]
PI_upper = summary_frame["obs_ci_upper"][0]
df_resid = model.df_resid  

t_critical = stats.t.ppf(1 - 0.05 / 2, df_resid)

ME = (PI_upper - PI_lower) / 2

SE_pred = ME / t_critical


print(f"Bodová předpověď (Y_hat): {Y_hat:.4f}")
print(f"95% Predikční Interval (PI): ({PI_lower:.4f}, {PI_upper:.4f})")
print(f"Standardní chyba predikce (SE_pred): {SE_pred:.4f}")