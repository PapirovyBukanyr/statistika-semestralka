import pandas as pd
import statsmodels.api as sm

df = pd.read_csv(
    "data_id.csv",
    sep=";",
    decimal=","
)

if 'parental_education_level' in df.columns:
    df['parental_education_level'] = df['parental_education_level'].fillna('None')
    df['parental_education_level'] = df['parental_education_level'].astype(str).str.title().replace('Na', 'None')
    df['parental_education_level'] = df['parental_education_level'].replace('None', 'None')

parental_map = {
    "High School": 0,
    "Master": 1,
    "Bachelor": 2,
    "None": 3
}
df["parental_education_level"] = df["parental_education_level"].map(parental_map)

gender_map = {
    "Male": 0,
    "Female": 1,
    "Other": 2
}
df["gender"] = df["gender"].map(gender_map)

job_map = {
    "No": 0,
    "Yes": 1
}
df["part_time_job"] = df["part_time_job"].map(job_map)


X = df[
    [
        "age",
        "gender",
        "study_hours_per_day",
        "social_media_hours",
        "netflix_hours",
        "part_time_job",
        "attendance_percentage",
        "sleep_hours",
        "exercise_frequency",
        "parental_education_level",
    ]
]

y = df["exam_score"]

X = sm.add_constant(X)


model = sm.OLS(y, X).fit()

print(model.summary())
