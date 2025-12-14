import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.contrast import ContrastResults
from scipy import stats
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate

# -----------------------
# UŽIVATELSKÉ NASTAVENÍ
# -----------------------
FILENAME = "data_id.csv"   
REPORT_PDF = "report_analysis.pdf"
OUTPUT_DIR = "outputs"
ALPHA = 0.05                 # hladina významnosti pro testy (5%)
CI = 0.95                    # konfidenční intervaly (95%)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------
# 0) Načtení a základní kontrola
# -----------------------
df = pd.read_csv(
    FILENAME,
    sep=";",          # tabulátor jako oddělovač
    decimal=",",       # desetinná čárka -> tečka
    engine="python"
)
# Rychlá kontrola sloupců a jejich typů
print("Sloupce v datasetu:", df.columns.tolist())
print(df.describe(include='all').T)

# Převedeme kategorické proměnné na typ 'category' pokud ještě nejsou
cat_vars = ['gender', 'part_time_job', 'parental_education_level']
for c in cat_vars:
    if c in df.columns:
        df[c] = df[c].astype('category')

# -----------------------
# 1) Grafická analýza
# 1.a) Histogramy spojitých proměnných + bodové dvojice
# -----------------------
# Identifikace spojitých proměnných (numerické)
num_cols = ['exam_score', 'age', 'study_hours_per_day', 'social_media_hours',
            'netflix_hours', 'attendance_percentage', 'sleep_hours', 'exercise_frequency']
num_cols = [c for c in num_cols if c in df.columns]

# Otevřeme PDF pro ukládání grafů
pp = PdfPages(REPORT_PDF)

# 1.a.1 Histogramy
plt.style.use('default')
n = len(num_cols)
cols = 2
rows = int(np.ceil(n / cols))
fig = plt.figure(figsize=(8.5, 11))
for i, c in enumerate(num_cols, 1):
    ax = fig.add_subplot(rows, cols, i)
    sns.histplot(df[c].dropna(), kde=True, ax=ax)
    ax.set_title(f'Histogram: {c}')
plt.tight_layout()
pp.savefig(fig)
plt.close(fig)

# 1.a.2 Bodové grafy dvojic (pairplot)
if len(num_cols) >= 2:
    # pár grafů může být velký — omezíme standardně na všechny numerické
    sns_pair = sns.pairplot(df[num_cols].dropna(), diag_kind='kde', plot_kws={'alpha':0.6, 's':20})
    sns_pair.fig.suptitle("Pairplot (dvojice spojitých proměnných)", y=1.02)
    pp.savefig(sns_pair.fig)
    plt.close(sns_pair.fig)

# 1.b Krabicové diagramy exam_score vs part_time_job a parental_education_level
for cat in ['part_time_job', 'parental_education_level']:
    if cat in df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(x=cat, y='exam_score', data=df, ax=ax)
        ax.set_title(f'Krabicový diagram: exam_score podle {cat}')
        # zvýraznění možných odlehlých hodnot: seřadíme IQR a ukažme body (seaborn udělá dotyčné)
        pp.savefig(fig)
        plt.close(fig)

# Komentář: detekce outlierů pomocí IQR (uložíme tabulku outlierů)
outlier_info = []
for c in ['exam_score']:
    Q1 = df[c].quantile(0.25)
    Q3 = df[c].quantile(0.75)
    IQR = Q3 - Q1
    low = Q1 - 1.5 * IQR
    high = Q3 + 1.5 * IQR
    outliers = df[(df[c] < low) | (df[c] > high)]
    outlier_info.append({'variable': c, 'n_outliers': len(outliers), 'low_bound': low, 'high_bound': high})
outlier_df = pd.DataFrame(outlier_info)
outlier_df.to_csv(os.path.join(OUTPUT_DIR, 'outlier_summary.csv'), index=False)

# -----------------------
# 2) (Poznámka: bod 2 v zadání není explicitně číslován; přejdeme na regresi)
# -----------------------

# -----------------------
# 3) Regresní analýza exam_score ~ ostatní
# 3.a) Vytvoření modelu a výběr proměnných (forward/backward + diagnostika)
# -----------------------

# Nejprve připravíme formuli s kategoriálními proměnnými (statsmodels formula notation)
exog_vars = ['age', 'C(gender)', 'study_hours_per_day', 'social_media_hours',
             'netflix_hours', 'C(part_time_job)', 'attendance_percentage',
             'sleep_hours', 'exercise_frequency', 'C(parental_education_level)']

# Kompozitní formule
formula_full = 'exam_score ~ ' + ' + '.join(exog_vars)
print("Plná formule:", formula_full)

# Fitneme plný model (OLS)
model_full = smf.ols(formula=formula_full, data=df).fit()
print("Plný model fitnut. Shrnutí:")
print(model_full.summary())

# Uložíme R^2 a adj R^2
r2_full = model_full.rsquared
r2_adj_full = model_full.rsquared_adj

# Funkce pro backward elimination na základě p-hodnot (alpha = 0.05)
def backward_elimination(data, response, candidates, alpha=0.05, verbose=True):
    """
    candidates: list of formula tokens, e.g. ['age', 'C(gender)', ...]
    Vrací konečnou formuli a fitnutý model.
    """
    current = candidates.copy()
    while True:
        formula = response + ' ~ ' + ' + '.join(current)
        model = smf.ols(formula=formula, data=data).fit()
        pvals = model.pvalues.drop('Intercept', errors='ignore')
        # Pokud nejsou p-hodnoty (např. singularita), break
        if pvals.empty:
            break
        max_p = pvals.max()
        if max_p > alpha:
            worst = pvals.idxmax()
            # pokud jde o dummy z kategorické proměnné, idx může vypadat jako 'C(cat)[T.level]'
            # Musíme najít, který kandidát obsahuje tu chybnou proměnnou
            # Snažíme se mapovat zpět na kandidáta: hledáme token, který je prefixem
            removed = None
            for cand in current:
                # porovnáme tokeny — jednoduché heuristické porovnání
                if worst.startswith(cand.replace('C(', 'C(')):
                    removed = cand
                    break
            # pokud jsme nenašli, zkusíme odstranit tu konkrétní "worst" proměnnou přímo
            if removed is None:
                # pokusíme se extrahovat název (pro případ 'C(var)[T.level]')
                if worst.startswith('C('):
                    # najdeme obsah až do ')'
                    varname = worst.split(']')[0]
                    # nebudeme riskovat — najdeme kandidáta s prefixem 'C(' + var
                    for cand in current:
                        if cand.startswith('C(') and cand.split('(')[1] in worst:
                            removed = cand
                            break
            if removed is None:
                # jako fallback odstraníme ten, jehož název se nejvíce shoduje (na základě substringu)
                for cand in current:
                    if cand in worst or worst in cand:
                        removed = cand
                        break
            if removed is None:
                # nelze rozhodnout — ukončíme
                if verbose:
                    print("Nelze určit, kterou proměnnou odstranit pro p-val:", worst)
                break
            current.remove(removed)
            if verbose:
                print(f"Backward: odstraňuji {removed} s p={max_p:.4f}")
        else:
            break
    final_formula = response + ' ~ ' + ' + '.join(current)
    final_model = smf.ols(formula=final_formula, data=data).fit()
    return final_formula, final_model

# Spustíme backward elimination
response = 'exam_score'
cand = exog_vars.copy()
formula_be, model_be = backward_elimination(df, response, cand, alpha=0.05, verbose=True)
print("Vybraný model (backward):", formula_be)
print(model_be.summary())

# Pro srovnání můžeme udělat i forward selection (AIC-based)
def forward_selection(data, response, candidates, threshold_in=0.05, verbose=True):
    included = []
    while True:
        changed=False
        excluded = list(set(candidates) - set(included))
        best_pval = 1
        best_candidate = None
        for cand in excluded:
            formula = response + ' ~ ' + ' + '.join(included + [cand]) if included else response + ' ~ ' + cand
            try:
                model = smf.ols(formula=formula, data=data).fit()
            except Exception:
                continue
            # vezmeme p-value právě přidané proměnné (souhrn může mít několik položek)
            # Pro kategoriální proměnnou bude více dummy, zkontrolujeme max p-value mezi jejími koefy
            pvals = model.pvalues
            # identifikujeme pvalue(y) pro koefy, které obsahují cand (heuristika)
            related = [p for p in pvals.index if cand.split('(')[-1].split(')')[0] in p or cand in p or p=='Intercept']
            # lepe: získáme p-values pro všechny koefy kromě intercept a porovnáme jejich max
            # ale jednoduchě zkontrolujeme p-value pro každý nový parametr mimo intercept:
            pv = pvals.drop('Intercept', errors='ignore').max()
            if pv < best_pval:
                best_pval = pv
                best_candidate = cand
        if best_candidate is not None and best_pval < threshold_in:
            included.append(best_candidate)
            changed=True
            if verbose:
                print(f"Forward: přidávám {best_candidate} s p(nejhorší koef.)={best_pval:.4f}")
        if not changed:
            break
    final_formula = response + ' ~ ' + ' + '.join(included) if included else response + ' ~ 1'
    final_model = smf.ols(formula=final_formula, data=data).fit()
    return final_formula, final_model

formula_fs, model_fs = forward_selection(df, response, exog_vars, threshold_in=0.05, verbose=True)
print("Vybraný model (forward):", formula_fs)
print(model_fs.summary())

# Porovnání: R^2 a upravené R^2 pro modely
models_info = [
    ('full', model_full.rsquared, model_full.rsquared_adj, model_full),
    ('backward', model_be.rsquared, model_be.rsquared_adj, model_be),
    ('forward', model_fs.rsquared, model_fs.rsquared_adj, model_fs)
]
info_df = pd.DataFrame([{'model': m[0], 'R2': m[1], 'R2_adj': m[2]} for m in models_info])
info_df.to_csv(os.path.join(OUTPUT_DIR, 'models_r2_comparison.csv'), index=False)
print(info_df)

# 3.a) Ověření možnosti zjednodušení modelu -> test nulovosti parametrů (F-test mezi plným a submodelem)
# Porovnáme plný model a backward submodel
f_test_res = model_full.compare_f_test(model_be)  # (F, pvalue, df_diff)
print("F-test (plný vs backward):", f_test_res)
# Uložíme výsledky
with open(os.path.join(OUTPUT_DIR, 'f_test_full_vs_backward.txt'), 'w') as f:
    f.write(f"F-test (full vs backward): F={f_test_res[0]}, p={f_test_res[1]}, df_diff={f_test_res[2]}\n")

# Zvolíme "dostatečný submodel" jako model_be (backward) — pokud p-hodnota F-testu > alpha, vyhoví zjednodušení
sufficient_model = model_be
sufficient_formula = formula_be

# 3.b) Tabulka odhadů, 95% intervalů, směrodatné odchylky a t-statistiky
params = sufficient_model.params
bse = sufficient_model.bse
tvalues = sufficient_model.tvalues
pvalues = sufficient_model.pvalues
conf = sufficient_model.conf_int(alpha=1-CI)
coef_table = pd.DataFrame({
    'coef': params,
    'std_err': bse,
    't': tvalues,
    'p_value': pvalues,
    f'CI_lower_{int(CI*100)}': conf[0],
    f'CI_upper_{int(CI*100)}': conf[1]
})
coef_table.to_csv(os.path.join(OUTPUT_DIR, 'coefficients_table.csv'))
print("Tabulka odhadů (sufficient model):")
print(tabulate(coef_table, headers='keys', tablefmt='psql'))

# 3.c) Nestranný odhad rozptylu závisle proměnné v submodelu
n = int(sufficient_model.nobs)
p = sufficient_model.df_model + 1  # počet parametrů včetně interceptu
SSE = np.sum(sufficient_model.resid**2)
sigma2_hat = SSE / (n - p)
sigma_hat = np.sqrt(sigma2_hat)
print(f"Odhad rozptylu sigma^2 (nestranný): {sigma2_hat:.6f}, sigma={sigma_hat:.6f}")

# 3.d) Test, že mají dvě úrovně zvolené kategoriální proměnné stejný vliv
# Implementujeme funkci, která vezme kategorickou proměnnou a dvě úrovně (jména úrovní)
def test_levels_equal(model, cat_var, level1, level2):
    """
    Test H0: koeficient (level1 - base) == koeficient (level2 - base)
    Předpoklad: ve fitnutém modelu byly použity dummy vytvořené statsmodels (C(var))
    level1, level2: řetězce přesné úrovně (např. 'High', 'Low')
    Vrací F-stat nebo t-test výsledky.
    """
    # Vytvoříme kontrast: rozdíl koefů odpovídajících kategoriím
    # Koef ve výsledcích má formát C(var)[T.level] (pokud základní level není explicitně zobrazen)
    def coef_name(var, lvl):
        return f"C({var})[T.{lvl}]"
    name1 = coef_name(cat_var, level1)
    name2 = coef_name(cat_var, level2)
    params_index = model.params.index.tolist()
    if name1 not in params_index or name2 not in params_index:
        raise ValueError(f"Některá úroveň nenalezena v koeficientech modelu: {name1}, {name2}. Zkontrolujte názvy úrovní.")
    # Hypothesis: coef_name1 - coef_name2 = 0
    R = np.zeros(len(params_index))
    i1 = params_index.index(name1)
    i2 = params_index.index(name2)
    R[i1] = 1
    R[i2] = -1
    # statsmodels requires 2D array for R
    R = R.reshape(1, -1)
    # f_test
    f_test = model.f_test(R)
    return f_test

# Příklad: pokud parental_education_level má úrovně 'High' a 'Low', použijte:
# (uživatel musí upravit názvy podle svého datasetu)
# try:
#     ftest_levels = test_levels_equal(sufficient_model, 'parental_education_level', 'High', 'Low')
#     print("Test, že dvě úrovně mají stejný vliv:", ftest_levels)
# except Exception as e:
#     print("Nelze provést test úrovní přímo (nutno upravit názvy úrovní):", e)

# Uložíme summary do textového souboru
with open(os.path.join(OUTPUT_DIR, 'model_summary.txt'), 'w') as f:
    f.write(sufficient_model.summary().as_text())

# -----------------------
# 4) Regresní diagnostika a grafická prezentace výsledků
# -----------------------

influence = OLSInfluence(sufficient_model)
standardized_residuals = influence.resid_studentized_internal
studentized_residuals = influence.resid_studentized_external
leverage = influence.hat_matrix_diag
cooks = influence.cooks_distance[0]

# 4.a) Graf standardizovaných reziduí vs doprovodné proměnné
predictors_to_plot = [p for p in ['study_hours_per_day', 'attendance_percentage', 'social_media_hours', 'sleep_hours'] if p in df.columns]
n_plots = 1 + len(predictors_to_plot)  # 1 pro fitted values vs residuals + jeden pro každý vybraný prediktor

# Výška figure přizpůsobíme počtu podgrafů
fig_height_per_plot = 3  # palce na jeden řádek, upravitelné
fig, axes = plt.subplots(nrows=n_plots, ncols=1, figsize=(8.5, fig_height_per_plot * n_plots))
# Pokud je pouze jeden subplot, axes nebude pole -> sjednotíme do seznamu
if n_plots == 1:
    axes = [axes]

# první graf: fitted values vs standardized residuals
ax0 = axes[0]
ax0.scatter(sufficient_model.fittedvalues, standardized_residuals, alpha=0.6, s=20)
ax0.axhline(0, linestyle='--')
ax0.set_xlabel('Fitted values')
ax0.set_ylabel('Standardized residuals')
ax0.set_title('Standardizované rezidua vs fitted values')

# další grafy: rezidua vs vybrané prediktory
for idx, pred in enumerate(predictors_to_plot, start=1):
    ax = axes[idx]
    ax.scatter(df[pred], standardized_residuals, alpha=0.6, s=20)
    ax.axhline(0, linestyle='--')
    ax.set_xlabel(pred)
    ax.set_ylabel('Standardized residuals')
    ax.set_title(f'Standardizované rezidua vs {pred}')

plt.tight_layout()
pp.savefig(fig)
plt.close(fig)

# Homoskedasticita: Breusch-Pagan test
bp_test = het_breuschpagan(sufficient_model.resid, sufficient_model.model.exog)
bp_labels = ['Lagrange multiplier stat', 'p-value', 'f-value', 'f p-value']
bp_res = dict(zip(bp_labels, bp_test))
print("Breusch-Pagan test:", bp_res)
with open(os.path.join(OUTPUT_DIR, 'breusch_pagan.txt'), 'w') as f:
    f.write(str(bp_res))

# 4.b) Standardized residua vs index pozorování + Durbin-Watson test
fig, ax = plt.subplots(figsize=(10,4))
ax.plot(standardized_residuals, marker='o', linestyle='None', markersize=4, alpha=0.7)
ax.axhline(0, linestyle='--')
ax.set_xlabel('Index pozorování')
ax.set_ylabel('Standardized residuals')
ax.set_title('Standardizovaná rezidua vs index pozorování')
pp.savefig(fig)
plt.close(fig)

dw = durbin_watson(sufficient_model.resid)
print(f"Durbin-Watson statistic: {dw:.4f}")
with open(os.path.join(OUTPUT_DIR, 'durbin_watson.txt'), 'w') as f:
    f.write(f"Durbin-Watson: {dw}\n")

# 4.c) Normalita reziduí: Q-Q plot + Shapiro-Wilk
fig = plt.figure(figsize=(8,5))
sm.qqplot(sufficient_model.resid, line='45', fit=True, ax=fig.add_subplot(111))
plt.title('Q-Q plot reziduí')
pp.savefig(fig)
plt.close(fig)

# Shapiro-Wilk
shapiro_res = stats.shapiro(sufficient_model.resid)
print("Shapiro-Wilk:", shapiro_res)
with open(os.path.join(OUTPUT_DIR, 'shapiro.txt'), 'w') as f:
    f.write(str(shapiro_res))

# 4.d) Předpověď a predikční interval pro první měření (první řádek dat)
first_obs = df.iloc[[0]]  # ponechává DataFrame
pred = sufficient_model.get_prediction(first_obs)
pred_summary = pred.summary_frame(alpha=1-CI)  # obsahuje mean, mean_se, mean_ci_lower/upper, obs_ci_lower/upper
pred_summary.to_csv(os.path.join(OUTPUT_DIR, 'first_observation_prediction.csv'))
print("Predikce pro první měření (interval spolehlivosti + predikční interval):")
print(pred_summary)

# -----------------------
# Uložení diagnostických grafů: leverage vs residua, Cook's distance
# -----------------------
fig, axes = plt.subplots(1,2, figsize=(12,5))
axes[0].scatter(leverage, standardized_residuals, s=20, alpha=0.6)
axes[0].set_xlabel('Leverage')
axes[0].set_ylabel('Standardized residuals')
axes[0].set_title('Leverage vs standardizovaná rezidua')
axes[1].stem(np.arange(len(cooks)), cooks, markerfmt=",")
axes[1].set_xlabel('Index')
axes[1].set_ylabel("Cook's distance")
axes[1].set_title("Cook's distance")
plt.tight_layout()
pp.savefig(fig)
plt.close(fig)

# Uložení reziduí a diagnostiky do CSV
diag_df = pd.DataFrame({
    'index': np.arange(len(df)),
    'standardized_residuals': standardized_residuals,
    'studentized_residuals': studentized_residuals,
    'leverage': leverage,
    'cooks_distance': cooks
})
diag_df.to_csv(os.path.join(OUTPUT_DIR, 'diagnostics.csv'), index=False)

# -----------------------
# 5) Závěr (zápis do PDF jako stránka s textem summarizujícím výsledky)
# -----------------------
from matplotlib.backends.backend_pdf import PdfPages
from textwrap import wrap

def add_text_page(pp, title, paragraphs):
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle(title, fontsize=14)
    plt.axis('off')
    y = 0.9
    for para in paragraphs:
        wrapped = "\n".join(wrap(para, 100))
        fig.text(0.05, y, wrapped, fontsize=10, va='top')
        y -= 0.12 * (para.count('\n') + 1)
    pp.savefig(fig)
    plt.close(fig)

# Shrnutí - automaticky generované (uživatel by měl doplnit vlastní interpretace)
summary_paragraphs = [
    "Závěr statistické analýzy (automatické shrnutí).",
    f"1) Výběr modelu: Použili jsme backward selection (p<={ALPHA}) a forward selection jako kontrolu. "
    f"Vybraný 'dostatečný' model: {sufficient_formula}. Pro tento model R^2 = {sufficient_model.rsquared:.4f}, "
    f"adjusted R^2 = {sufficient_model.rsquared_adj:.4f}.",
    f"2) Test zjednodušení plného modelu na zvolený submodel (F-test): výsledky uloženy v outputs/f_test_full_vs_backward.txt. "
    f"Pokud p-value > {ALPHA}, zjednodušení je akceptovatelné (nelze zamítnout H0 o nulovosti parametrů vynechaných).",
    f"3) Koeficienty, jejich standardní chyby a 95% intervaly jsou uloženy v outputs/coefficients_table.csv. Odhad rozptylu sigma^2 = {sigma2_hat:.6f}.",
    f"4) Diagnostika: Breusch-Pagan test (heteroskedasticita) -> viz outputs/breusch_pagan.txt. Durbin-Watson = {dw:.4f} (viz outputs/durbin_watson.txt). "
    f"Shapiro-Wilk test pro normálnost reziduí -> viz outputs/shapiro.txt a Q-Q plot v reportu. Problémy s předpoklady identifikujte z grafů v PDF.",
    f"5) Predikce pro první pozorování (bodová předpověď a predikční interval) jsou uloženy v outputs/first_observation_prediction.csv.",
    "Doporučení: zkontrolujte vliv silných odlehlých hodnot (Cook's distance), případně proveďte robustní regresi nebo transformaci proměnných, pokud porušení předpokladů významně ovlivňuje odhady."
]

add_text_page(pp, "Závěr a interpretace (automatické shrnutí)", summary_paragraphs)

# Zavřeme PDF
pp.close()
print(f"Hotovo. PDF report uložen jako {REPORT_PDF}. Další výstupy v složce '{OUTPUT_DIR}'.")

# -----------------------
# DOPLŇUJÍCÍ POKYNY PRO STUDENTA (do textu projektu vložte tyto body)
# -----------------------
instructions = """
Doplňující pokyny (doporučeno uvést v textu projektu):
- Na první straně uveďte název, vaše jméno a identifikační číslo.
- Popište, které proměnné považujete za kategorické a jak byly zakódovány (reference level).
- Pečlivě komentujte splnění předpokladů lineární regrese: linearita, homoskedasticita, nezávislost reziduí, normalita.
- Pokud jste použili automatický výběr proměnných (forward/backward), uveďte přesnou metodu (kritérium) a proč.
- Uveďte významnost výsledků, interpretuje koeficienty v praktickém kontextu (např. o kolik se změní expected exam_score při x jednotkách změny study_hours_per_day).
- Přidejte diskusi o možném vlivu odlehlých měření a multikolinearitě (možnost VIF).
- Uveďte, že byl použit software Python (verze) a knihovny: pandas, numpy, statsmodels, seaborn, matplotlib, scipy.
"""
with open(os.path.join(OUTPUT_DIR, 'instructions_for_report.txt'), 'w') as f:
    f.write(instructions)

# Volitelně: spočítáme VIF pro numerické proměnné (kontrola multikolinearity)
from statsmodels.stats.outliers_influence import variance_inflation_factor
# Pro VIF potřebujeme návrhovou matici bez konstanty
exog_for_vif = sm.add_constant(df[[c for c in ['age','study_hours_per_day','social_media_hours','netflix_hours','attendance_percentage','sleep_hours','exercise_frequency'] if c in df.columns]].dropna())
vif_data = pd.DataFrame()
vif_data['feature'] = exog_for_vif.columns
vif_data['VIF'] = [variance_inflation_factor(exog_for_vif.values, i) for i in range(exog_for_vif.shape[1])]
vif_data.to_csv(os.path.join(OUTPUT_DIR, 'vif.csv'), index=False)

print("VIF uložen do outputs/vif.csv")
