import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

FILE_NAME = 'data_id.csv'
CONTINUOUS_COLS = [
    'exam_score', 'age', 'study_hours_per_day', 'social_media_hours',
    'netflix_hours', 'attendance_percentage', 'sleep_hours', 'exercise_frequency'
]

try:
    df = pd.read_csv(FILE_NAME, sep=';', decimal=',')
except FileNotFoundError:
    print(f"Chyba: Soubor '{FILE_NAME}' nebyl nalezen.")
    exit()

for col in CONTINUOUS_COLS:
    df[col] = pd.to_numeric(df[col], errors='coerce')

cols_to_plot = [col for col in CONTINUOUS_COLS if col in df.columns]
if cols_to_plot:
    sns.pairplot(df[cols_to_plot])
    plt.suptitle('Histograms and Scatter Plots', y=1.02)
    plt.savefig('continuous_plots.jpg', format='jpg')
    plt.close()
    print("Vytvořen soubor 'continuous_plots.jpg' (Histogramy a bodové grafy).")

if 'parental_education_level' in df.columns:
    df['parental_education_level'] = df['parental_education_level'].fillna('None')
    df['parental_education_level'] = df['parental_education_level'].astype(str).str.title().replace('Na', 'None')
    df['parental_education_level'] = df['parental_education_level'].replace('None', 'None')

if 'exam_score' in df.columns and 'part_time_job' in df.columns and 'parental_education_level' in df.columns:
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    sns.boxplot(x='part_time_job', y='exam_score', data=df, ax=axes[0])
    axes[0].set_title('Exam Score by Part-Time Job Status')

    category_order = ['None', 'High School', 'Bachelor', 'Master'] 
    existing_categories = [cat for cat in category_order if cat in df['parental_education_level'].unique()]
    
    sns.boxplot(x='parental_education_level', y='exam_score', data=df, ax=axes[1], order=existing_categories)
    axes[1].set_title('Exam Score by Parental Education Level')
    axes[1].tick_params(axis='x', rotation=15)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('box_plots.jpg', format='jpg')
    plt.close()
    print("Vytvořen soubor 'box_plots.jpg' (Krabicové diagramy).")
else:
    print("Nelze vykreslit krabicové diagramy, chybí některé klíčové sloupce.")
    
numeric_cols = [col for col in CONTINUOUS_COLS if col != 'exam_score' and col in df.columns]

if numeric_cols:
    for col in numeric_cols:
        plt.figure(figsize=(6, 4))
        sns.scatterplot(x=col, y='exam_score', data=df)
        sns.regplot(x=col, y='exam_score', data=df, scatter=False, color='red')

        plt.title(f'Exam Score vs {col}')
        plt.tight_layout()
        plt.savefig(f'exam_score_vs_{col}.jpg', format='jpg')
        plt.close()

    print("Vytvořeny bodové grafy exam_score vs numerické proměnné.")

categorical_cols = df.select_dtypes(exclude=['number']).columns.tolist()

categorical_cols = [col for col in categorical_cols if col != 'exam_score']

if categorical_cols:
    for col in categorical_cols:
        plt.figure(figsize=(7, 4))
        sns.boxplot(x=col, y='exam_score', data=df)
        plt.title(f'Exam Score by {col}')
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(f'exam_score_by_{col}.jpg', format='jpg')
        plt.close()

    print("Vytvořeny boxploty exam_score vs kategoriální proměnné.")
