from pathlib import Path
import pandas as pd
import numpy as np

def genera_dati_esempio(cartella="dati_esempio", seme=42):
  cart = Path(cartella)
  cart.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(seme)
  date_totali = pd.date_range(start="2020-01-01", periods=1000, freq="B")

  config_assets = {
      "asset_1": {"vol": 0.15, "ritardo": 0, "prezzo_iniziale": 100.0},
      "asset_2": {"vol": 0.25, "ritardo": 0, "prezzo_iniziale": 50.0},
      "asset_3": {"vol": 0.12, "ritardo": 3, "prezzo_iniziale": 120.0}
  }

  percorsi_file = {}
  for nome, cfg in config_assets.items():
    ritardo = cfg["ritardo"]
    date_asset = date_totali[ritardo:]
    n_giorni = len(date_asset)

    vol_giornaliera = cfg["vol"] / np.sqrt(252)
    rendimenti = rng.normal(loc=0.0003, scale=vol_giornaliera, size=n_giorni)
    prezzi_close = cfg["prezzo_iniziale"] * np.exp(np.cumsum(rendimenti))

    prezzi_open = prezzi_close * (1 + rng.normal(0, 0.002, size=n_giorni))
    prezzi_high = np.maximum(prezzi_open, prezzi_close) * (1 + np.abs(rng.normal(0, 0.005, size=n_giorni)))
    prezzi_low = np.minimum(prezzi_open, prezzi_close) * (1 - np.abs(rng.normal(0, 0.005, size=n_giorni)))
    volumi = rng.integers(50000, 1500000, size=n_giorni)

    df = pd.DataFrame({
        "Open": prezzi_open,
        "High": prezzi_high,
        "Low": prezzi_low,
        "Close": prezzi_close,
        "Volume": volumi
    }, index=date_asset)

    df.index.name = "Date"
    percorso_csv = cart / f"{nome}.csv"
    df.to_csv(percorso_csv)
    percorsi_file[nome] = percorso_csv

  return percorsi_file

if __name__ == "__main__":
  genera_dati_esempio()
