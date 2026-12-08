"""Klasifikácia návštev e-shopu podľa nákupného zámeru."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Grafy ukladáme, netreba zatvárať žiadne okná.
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay
from eda import sprav_eda
from siete import sprav_siete

priecinok = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data', type=Path, default=priecinok / 'online_shoppers.csv',
                    help='Cesta k vstupnému CSV')
parser.add_argument('--out', type=Path, default=priecinok / 'runs',
                    help='Priečinok pre výsledky nového behu')
args = parser.parse_args()
if not args.data.is_file():
    parser.error(f'Vstupné CSV neexistuje: {args.data}. Použi --data.')
vysledky = args.out.resolve()
ukazky = (priecinok / 'vysledky').resolve()
if vysledky == ukazky or ukazky in vysledky.parents:
    parser.error('Pre nový beh vyber iný priečinok než vysledky s ukážkami.')
model_vystup = vysledky / '01_jednoduchy_model'
eda_vystup = vysledky / '02_eda'
siet_vystup = vysledky / '03_neuronova_siet'
bonus_vystup = vysledky / '04_bonusy'
# %% 1. NAČÍTANIE A ČISTENIE DÁT
try:
    povodne = pd.read_csv(args.data, na_values=['null', 'undefined', 'None'])
except (OSError, ValueError) as chyba:
    parser.error(f'Vstupné CSV sa nedá načítať: {chyba}')
kategorie = ['Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType']
cisla = [
    'Administrative', 'Administrative_Duration', 'Informational', 'ProductRelated',
    'ProductRelated_Duration', 'BounceRates', 'ExitRates', 'PageValues', 'SpecialDay',
]
kody = {'OperatingSystems': 8, 'Browser': 13, 'Region': 9, 'TrafficType': 20}
logicke = ['Weekend', 'Revenue']
pozadovane = [*cisla, *kategorie, *logicke]
chybajuce = set(pozadovane).difference(povodne.columns)
if chybajuce:
    parser.error('V CSV chýbajú stĺpce: ' + ', '.join(sorted(chybajuce)))
povodne['Month'] = povodne['Month'].replace({'Jun': 'June'})
for stlpec in [*cisla, *kody]:
    povodne[stlpec] = pd.to_numeric(povodne[stlpec], errors='coerce')
for stlpec in logicke:
    povodne[stlpec] = (
        povodne[stlpec].astype('string').str.strip().str.lower()
        .map({'true': True, 'false': False, '1': True, '0': False, '1.0': True, '0.0': False})
    )
# Identifikátor nepomáha predikcii; Informational_Duration má 66 % chýbajúcich údajov.
data = povodne[pozadovane].copy()
pocet_pred = len(data)
data = data.dropna().copy()
print('Odstránené neúplné návštevy:', pocet_pred-len(data))

# Pravidlá vychádzajú z popisu stĺpcov v zadaní.
platne = pd.Series(True, index=data.index)
for stlpec in ['Administrative', 'Informational', 'ProductRelated']:
    platne &= (data[stlpec] >= 0) & (data[stlpec] % 1 == 0) & np.isfinite(data[stlpec])
for stlpec in ['Administrative_Duration', 'ProductRelated_Duration', 'PageValues']:
    platne &= (data[stlpec] >= 0) & np.isfinite(data[stlpec])
for stlpec in ['BounceRates', 'ExitRates', 'SpecialDay']:
    platne &= data[stlpec].between(0, 1)
for stlpec, maximum in kody.items():
    platne &= data[stlpec].between(1, maximum) & (data[stlpec] % 1 == 0)
platne &= data.Month.isin(['Jan','Feb','Mar','Apr','May','June','Jul','Aug','Sep','Oct','Nov','Dec'])
platne &= data.VisitorType.isin(['Returning_Visitor','New_Visitor','Other'])
pocet_pred = len(data)
data = data.loc[platne].copy()
print('Odstránené neplatné návštevy:', pocet_pred-len(data))
print('Po čistení:', data.shape)

# %% 2. VSTUPY A PRÍPRAVA DÁT
X = data.drop(columns='Revenue')  # Odpoveď nesmie byť medzi vstupmi.
y = data.Revenue.astype(int)     # 0 = nenakúpil, 1 = nakúpil.


def rozdel_data(train_pomer, val_pomer, test_pomer):
    # Rozdelíme najprv test, potom zo zvyšku validáciu.
    try:
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_pomer, stratify=y, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_pomer/(train_pomer+val_pomer),
            stratify=y_temp, random_state=42)
    except ValueError:
        parser.error('Na stratifikované rozdelenie treba viac platných návštev oboch tried.')
    if any(part.nunique() != 2 for part in (y_train, y_val, y_test)):
        parser.error('Tréningová, validačná aj testovacia množina musia obsahovať obe triedy.')
    return X_train, X_val, X_test, y_train, y_val, y_test


def vytvor_pripravu():
    # Číselné kódy OS či prehliadača sú kategórie, nie číselné veličiny.
    return ColumnTransformer([
        ('cisla', StandardScaler(), cisla),
        ('kategorie', OneHotEncoder(handle_unknown='ignore', sparse_output=False), kategorie),
        ('vikend', 'passthrough', ['Weekend'])])


def vytvor_model(klasifikator):
    # Pipeline pri fit() naučí scaler aj model iba z tréningu.
    return Pipeline([('priprava', vytvor_pripravu()), ('model', klasifikator)])


def vyhodnot(model, mnoziny):
    X_train, X_val, X_test, y_train, y_val, y_test = mnoziny
    vysledok = {}
    for nazov, vstupy, odpovede in [
        ('train', X_train, y_train), ('val', X_val, y_val), ('test', X_test, y_test)
    ]:
        predikcia = model.predict(vstupy)
        vysledok[nazov+'_accuracy'] = accuracy_score(odpovede, predikcia)
        vysledok[nazov+'_f1'] = f1_score(odpovede, predikcia, zero_division=0)
        vysledok[nazov+'_recall'] = recall_score(odpovede, predikcia, zero_division=0)
        vysledok[nazov+'_precision'] = precision_score(odpovede, predikcia, zero_division=0)
    return vysledok


# %% 3. JEDNODUCHÝ MODEL A ŠTYRI EXPERIMENTY
pomery = [(0.60,0.20,0.20), (0.70,0.15,0.15), (0.80,0.10,0.10), (0.65,0.15,0.20)]
mnoziny_podla_pomeru = {pomer: rozdel_data(*pomer) for pomer in pomery}
if mnoziny_podla_pomeru[(0.70, 0.15, 0.15)][3].value_counts().min() < 3:
    parser.error('Na trojnásobnú krížovú validáciu treba v tréningu aspoň tri návštevy z každej triedy.')
for cesta in [model_vystup, eda_vystup, siet_vystup, bonus_vystup]:
    cesta.mkdir(parents=True, exist_ok=True)
tabulka = []
najlepsie_f1 = -1
for cislo, pomer in enumerate(pomery, start=1):
    mnoziny = mnoziny_podla_pomeru[pomer]
    X_train, X_val, X_test, y_train, y_val, y_test = mnoziny
    model = vytvor_model(LogisticRegression(max_iter=2000))
    model.fit(X_train, y_train)
    metriky = vyhodnot(model, mnoziny)
    riadok = {'experiment':cislo, 'train_val_test':'/'.join(f'{p:.0%}' for p in pomer)}
    riadok.update(metriky)
    tabulka.append(riadok)
    # Test nepoužívame na výber, rozhoduje validačné F1.
    if metriky['val_f1'] > najlepsie_f1:
        najlepsie_f1 = metriky['val_f1']
        najlepsi_model = model
        najlepsie_mnoziny = mnoziny
        najlepsi_experiment = cislo
pd.DataFrame(tabulka).to_csv(model_vystup/'experimenty.csv', index=False)

# Matice iba pre vybraný model.
X_train, X_val, X_test, y_train, y_val, y_test = najlepsie_mnoziny
fig, osi = plt.subplots(1, 2, figsize=(10, 4))
for os, vstupy, odpovede, nazov in [
    (osi[0],X_train,y_train,'Tréning'), (osi[1],X_test,y_test,'Test')
]:
    ConfusionMatrixDisplay.from_predictions(odpovede, najlepsi_model.predict(vstupy),
        labels=[0,1], display_labels=['Nenakúpil','Nakúpil'], cmap='Blues', colorbar=False, ax=os)
    os.set(title=nazov, xlabel='Predpoveď', ylabel='Skutočnosť')
fig.suptitle(f'Jednoduchý model — experiment {najlepsi_experiment}')
fig.tight_layout()
fig.savefig(model_vystup/'konfuzne_matice.png', dpi=150)
plt.close(fig)
print('Jednoduchý model hotový.', flush=True)

# %% 4. EDA: PÄŤ VZŤAHOV, PÄŤ DRUHOV GRAFOV
sprav_eda(povodne, data, eda_vystup)
print('EDA hotová.', flush=True)

# %% 5. NEURÓNOVÉ SIETE
# Rovnaké rozdelenie 70/15/15 pre všetky siete aj bonusové modely.
mnoziny = mnoziny_podla_pomeru[(0.70, 0.15, 0.15)]
X_train, X_val, X_test, y_train, y_val, y_test = mnoziny
priprava = vytvor_pripravu()
# Fit iba na tréningu; val a test použijú už naučené nastavenia.
train = priprava.fit_transform(X_train).astype(np.float32)
val = priprava.transform(X_val).astype(np.float32)
test = priprava.transform(X_test).astype(np.float32)
sprav_siete(train, val, test, y_train, y_val, y_test, siet_vystup)
print('Neurónové siete hotové.', flush=True)

# %% 6. BONUS: POROVNANIE TROCH METÓD
modely = {
    'Logisticka regresia':LogisticRegression(max_iter=2000),
    'Rozhodovaci strom':DecisionTreeClassifier(max_depth=6,min_samples_leaf=10,random_state=42),
    'Nahodny les':RandomForestClassifier(n_estimators=100,max_depth=12,min_samples_leaf=5,
                                        random_state=42,n_jobs=2)
}
tabulka = []
for nazov, klasifikator in modely.items():
    model = vytvor_model(klasifikator)
    model.fit(X_train, y_train)
    riadok = {'model':nazov}
    riadok.update(vyhodnot(model, mnoziny))
    tabulka.append(riadok)
pd.DataFrame(tabulka).to_csv(bonus_vystup/'porovnanie_modelov.csv', index=False)

# %% 7. BONUS: GRID SEARCH, 12 KOMBINÁCIÍ
hladanie = GridSearchCV(
    vytvor_model(DecisionTreeClassifier(random_state=42)),
    param_grid={'model__max_depth':[3,5,8,None], 'model__min_samples_leaf':[1,5,20]},
    scoring='f1', cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=42),
    return_train_score=True, n_jobs=1)
hladanie.fit(X_train, y_train)
cv = pd.DataFrame(hladanie.cv_results_)
tabulka = pd.DataFrame({
    'max_depth':[str(p['model__max_depth']) for p in cv.params],
    'min_samples_leaf':[p['model__min_samples_leaf'] for p in cv.params],
    'cv_train_f1':cv.mean_train_score, 'cv_val_f1':cv.mean_test_score,
    'cv_val_f1_std':cv.std_test_score, 'poradie':cv.rank_test_score
})
# Najlepší aj najhorší model určí CV; až potom meriame ich train/test výsledky.
for index in [hladanie.best_index_, int(cv.mean_test_score.to_numpy().argmin())]:
    model = vytvor_model(DecisionTreeClassifier(random_state=42))
    model.set_params(**cv.loc[index,'params'])
    model.fit(X_train, y_train)
    for nazov, hodnota in vyhodnot(model, mnoziny).items():
        tabulka.loc[index, nazov] = hodnota
# Jedna tabuľka: všetkých 12 konfigurácií a finálne metriky vybranej dvojice.
tabulka.to_csv(bonus_vystup/'grid_search.csv', index=False)
print(f'\nHotovo. Výsledky sú v adresári {vysledky}.', flush=True)
