"""Časť 3: učenie siete, EarlyStopping a päť experimentov."""
from copy import deepcopy
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay

SEED = 42


def trenovanie(X_train, X_val, y_train, y_val, vrstvy, lr, early, max_epochs=300):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    # Všetky siete bežia na CPU. Rovnaké semeno umožní férové porovnanie.
    xt = torch.tensor(X_train, dtype=torch.float32)
    xv = torch.tensor(X_val, dtype=torch.float32)
    yt = torch.tensor(np.asarray(y_train), dtype=torch.float32).reshape(-1,1)
    yv = torch.tensor(np.asarray(y_val), dtype=torch.float32).reshape(-1,1)
    blocks = []
    vstupy = X_train.shape[1]
    for pocet in vrstvy:
        blocks += [nn.Linear(vstupy, pocet), nn.ReLU()]
        vstupy = pocet
    blocks.append(nn.Linear(vstupy, 1))
    model = nn.Sequential(*blocks)
    # Loss obsahuje aj sigmoid; pri predikcii ho použijeme samostatne.
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    best_loss, best_epoch, waiting, best_state = float('inf'), 0, 0, None
    for epoch in range(1, max_epochs+1):
        model.train()
        poradie = torch.randperm(len(xt))
        for batch in poradie.split(128):
            optimizer.zero_grad()
            loss = loss_fn(model(xt[batch]), yt[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_logits, val_logits = model(xt), model(xv)
            train_loss = loss_fn(train_logits,yt).item()
            val_loss = loss_fn(val_logits,yv).item()
            train_acc = ((train_logits >= 0) == (yt >= 0.5)).float().mean().item()
            val_acc = ((val_logits >= 0) == (yv >= 0.5)).float().mean().item()
        history.append({'epoch':epoch, 'train_loss':train_loss, 'val_loss':val_loss,
                        'train_accuracy':train_acc, 'val_accuracy':val_acc})
        # EarlyStopping: čakáme 10 epôch bez zlepšenia aspoň o 0.0001.
        if val_loss < best_loss - 0.0001:
            best_loss, best_epoch, waiting = val_loss, epoch, 0
            best_state = deepcopy(model.state_dict())
        else:
            waiting += 1
        if early and waiting >= 10:
            break
    if early:
        model.load_state_dict(best_state)  # Obnovíme najlepšiu validačnú epochu.
    return model, pd.DataFrame(history), best_epoch


def predikuj(model, X):
    model.eval()
    with torch.no_grad():
        pravdepodobnosti = torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).numpy().ravel()
    return (pravdepodobnosti >= 0.5).astype(int)


def graf_siete(historia, najlepsia_epocha, early, y_train, pred_train, y_test, pred_test, cesta, nazov):
    # V jednom obrázku je priebeh aj obe požadované konfúzne matice.
    fig, osi = plt.subplots(2, 2, figsize=(11, 8))
    osi[0, 0].plot(historia.epoch, historia.train_loss, label='Tréning')
    osi[0, 0].plot(historia.epoch, historia.val_loss, label='Validácia')
    osi[0, 0].set(title='Priebeh chyby', xlabel='Epocha', ylabel='Loss')
    osi[0, 1].plot(historia.epoch, historia.train_accuracy, label='Tréning')
    osi[0, 1].plot(historia.epoch, historia.val_accuracy, label='Validácia')
    osi[0, 1].set(title='Priebeh úspešnosti', xlabel='Epocha', ylabel='Accuracy')
    for os in osi[0]:
        if early:
            os.axvline(najlepsia_epocha, color='gray', linestyle='--', label='Obnovená epocha')
        os.legend()
    for os, skutocnost, predikcia, titul in [
        (osi[1, 0], y_train, pred_train, 'Tréning'),
        (osi[1, 1], y_test, pred_test, 'Test')
    ]:
        ConfusionMatrixDisplay.from_predictions(skutocnost, predikcia, labels=[0, 1],
            display_labels=['Nenakúpil', 'Nakúpil'], cmap='Blues', colorbar=False, ax=os)
        os.set(title=titul, xlabel='Predpoveď', ylabel='Skutočnosť')
    fig.suptitle(nazov)
    fig.tight_layout()
    fig.savefig(cesta, dpi=150)
    plt.close(fig)


def sprav_siete(X_train, X_val, X_test, y_train, y_val, y_test, vystup):
    konfiguracie = [
        ('pretrenovana', (128, 64), 0.003, False),
        ('early_stopping', (128, 64), 0.003, True),
        ('exp1', (64, 32), 0.001, True),
        ('exp2', (64, 32), 0.0003, True),
        ('exp3', (64, 32), 0.003, True),
        ('exp4', (32,), 0.001, True),
        ('exp5', (128, 64), 0.001, True)
    ]
    vysledky = []
    priebehy = {}
    for nazov, vrstvy, lr, early in konfiguracie:
        print('Trénujem sieť:', nazov, flush=True)
        model, historia, najlepsia_epocha = trenovanie(X_train, X_val, y_train, y_val, vrstvy, lr, early)
        pred_train = predikuj(model, X_train)
        pred_val = predikuj(model, X_val)
        pred_test = predikuj(model, X_test)
        riadok = {
            'model':nazov, 'vrstvy':str(vrstvy), 'learning_rate':lr,
            'epoc_spustene':len(historia),
            'epocha_modelu':najlepsia_epocha if early else len(historia)
        }
        for meno, skutocnost, predikcia in [
            ('train', y_train, pred_train), ('val', y_val, pred_val), ('test', y_test, pred_test)
        ]:
            riadok[meno+'_accuracy'] = accuracy_score(skutocnost, predikcia)
            riadok[meno+'_f1'] = f1_score(skutocnost, predikcia, zero_division=0)
            riadok[meno+'_recall'] = recall_score(skutocnost, predikcia, zero_division=0)
            riadok[meno+'_precision'] = precision_score(skutocnost, predikcia, zero_division=0)
        vysledky.append(riadok)
        # Pomocné priebehy držíme len v pamäti, neukladáme ďalších 7 CSV.
        priebehy[nazov] = (historia, najlepsia_epocha, early, pred_train, pred_test)

    tabulka = pd.DataFrame(vysledky)
    tabulka.to_csv(vystup/'siete.csv', index=False)
    experimenty = tabulka[tabulka.model.str.startswith('exp')]
    najlepsi = experimenty.loc[experimenty.val_f1.idxmax(), 'model']
    najhorsi = experimenty.loc[experimenty.val_f1.idxmin(), 'model']
    # Uložíme iba grafy, ktoré žiada zadanie.
    vybrane = [
        ('pretrenovana', '01_pretrenovanie.png', 'Sieť bez EarlyStopping'),
        ('early_stopping', '02_early_stopping.png', 'Tá istá sieť s EarlyStopping'),
        (najlepsi, '03_najlepsia.png', 'Najlepší experiment: '+najlepsi),
        (najhorsi, '04_najhorsia.png', 'Najhorší experiment: '+najhorsi)
    ]
    for nazov, subor, titul in vybrane:
        historia, epocha, early, pred_train, pred_test = priebehy[nazov]
        graf_siete(historia, epocha, early, y_train, pred_train, y_test, pred_test, vystup/subor, titul)
    return tabulka
