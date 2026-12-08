"""Časť 2: päť vzťahov v dátach, každý zobrazený iným grafom."""
import numpy as np
import matplotlib.pyplot as plt


def sprav_eda(povodne, ocistene, vystup):
    # Pracujeme pred kódovaním, preto sú kategórie stále čitateľné.
    typy = ['Returning_Visitor', 'New_Visitor', 'Other']
    data = ocistene

    # 1. Typ návštevníka a podiel nákupov — stĺpcový graf.
    skupiny = data.groupby('VisitorType')['Revenue'].agg(['mean', 'size']).reindex(typy)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(typy, skupiny['mean'] * 100)
    for i, typ in enumerate(typy):
        podiel = skupiny.loc[typ, 'mean']
        pocet = skupiny.loc[typ, 'size']
        if np.isfinite(podiel):
            ax.text(i, podiel*100 + 0.7, f'{podiel:.1%}\nn={int(pocet)}', ha='center')
    ax.set(title='Typ návštevníka a nákup', xlabel='Typ návštevníka', ylabel='Podiel nákupov (%)')
    ax.set_ylim(0, 35)
    fig.tight_layout()
    fig.savefig(vystup/'01_typ_navstevnika.png', dpi=150)
    plt.close(fig)

    # 2. Mesiac a podiel nákupov — pôvodné aj očistené dáta.
    mesiace = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'June', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    pozicie = range(1, 13)
    pred = povodne.groupby('Month')['Revenue'].mean().reindex(mesiace)
    po = data.groupby('Month')['Revenue'].mean().reindex(mesiace)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(pozicie, pred*100, marker='o', linestyle='--', label='Pôvodné dáta')
    ax.plot(pozicie, po*100, marker='s', label='Očistené dáta')
    ax.set_xticks(pozicie, mesiace)
    ax.set(title='Mesiac a nákup pred a po čistení', xlabel='Mesiac', ylabel='Podiel nákupov (%)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(vystup/'02_mesiace.png', dpi=150)
    plt.close(fig)

    # 3. Počet produktových stránok a čas — bodový graf, bez Revenue.
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(np.log1p(data.ProductRelated), np.log1p(data.ProductRelated_Duration),
               s=9, alpha=0.15, edgecolors='none')
    # ln(1+x) umožní zobraziť nulové hodnoty aj veľké čísla.
    ax.set(title='Produktové stránky a čas', xlabel='ln(1 + počet stránok)',
           ylabel='ln(1 + čas na produktových stránkach v sekundách)')
    fig.tight_layout()
    fig.savefig(vystup/'03_stranky_a_cas.png', dpi=150)
    plt.close(fig)

    # 4. Typ návštevníka a ExitRates — boxplot, bez Revenue.
    skupiny = [data.loc[data.VisitorType == typ, 'ExitRates'] for typ in typy]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(skupiny, flierprops={'markersize':2, 'alpha':0.25})
    ax.set_xticks([1, 2, 3], typy)
    ax.set(title='Typ návštevníka a miera odchodu', xlabel='Typ návštevníka', ylabel='ExitRates (0–1)')
    fig.tight_layout()
    fig.savefig(vystup/'04_typ_a_exit.png', dpi=150)
    plt.close(fig)

    # 5. Vzťahy medzi vstupmi — korelačná heatmapa.
    stlpce = ['Administrative', 'Administrative_Duration', 'ProductRelated',
              'ProductRelated_Duration', 'BounceRates', 'ExitRates']
    # Korelácia poradí hodnôt je Spearmanova korelácia.
    korelacie = data[stlpce].rank().corr()
    nazvy = ['Admin. stránky', 'Admin. čas', 'Produkt. stránky', 'Produkt. čas', 'BounceRates', 'ExitRates']
    fig, ax = plt.subplots(figsize=(10, 8))
    mapa = ax.imshow(korelacie, vmin=-1, vmax=1, cmap='coolwarm')
    ax.set_xticks(range(6), nazvy, rotation=45, ha='right')
    ax.set_yticks(range(6), nazvy)
    for i in range(6):
        for j in range(6):
            hodnota = korelacie.iloc[i, j]
            farba = 'white' if abs(hodnota) > 0.6 else 'black'
            ax.text(j, i, f'{hodnota:.2f}', ha='center', va='center', color=farba)
    fig.colorbar(mapa, ax=ax, label='Spearmanova korelácia')
    ax.set_title('Súvislosti medzi vstupnými vlastnosťami')
    fig.tight_layout()
    fig.savefig(vystup/'05_korelacie.png', dpi=150)
    plt.close(fig)
