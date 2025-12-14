import pandas as pd
import statsmodels.api as sm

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


print(model.summary())
print(model.mse_resid)