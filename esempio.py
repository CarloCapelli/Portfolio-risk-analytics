import pandas as pd
import numpy as np
import risklab
from risklab import carica_prezzi, calcola_rendimenti, statistiche_annue, correlazioni
from pathlib import Path
from genera_dati import genera_dati_esempio

def main():
    file_per_asset=genera_dati_esempio()
    prezzi = carica_prezzi(file_per_asset)
    rend = calcola_rendimenti(prezzi)
    stats = statistiche_annue(rend, np.array([1/3, 1/3, 1/3]))
    print("Riepilogo portafoglio equipesato:")
    for k, v in stats.items():
        if not k == "rapporto":
            print(f"{k}: {v*100:.2f}%")
        else:
            print(f"{k}: {v:.2f}")
    corr = correlazioni(rend)
    print("Matrice correlazione")
    print(corr)
    print(f"Correlazione asset 1 e 2: {corr.loc['asset_1','asset_2']:.2f}")
    print(f"Correlazione asset 2 e 3: {corr.loc['asset_2','asset_3']:.2f}")
    print(f"Correlazione asset 1 e 3: {corr.loc['asset_1','asset_3']:.2f}")

if __name__ == "__main__":
    main()
