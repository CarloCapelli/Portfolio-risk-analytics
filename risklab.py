import numpy as np
import pandas as pd

def calcola_rendimenti(prezzi):
  '''
  Calcola i rendimenti percentuali espressi come frazione decimale a partire da una serie o dataframe di prezzi.

  Parametri:
  ----------
  prezzi : pd.Series o pd.DataFrame o array-like
      I prezzi storici degli asset.

  Ritorna:
  -------
  pd.Series o pd.DataFrame
      I rendimenti percentuali calcolati come variazione frazionaria, senza righe nulle.
  '''
  if isinstance(prezzi, (pd.Series, pd.DataFrame)):
    if prezzi.empty:
      raise ValueError("Input non valido")
    return prezzi.pct_change(fill_method=None).dropna()

  prezzi_arr = np.asarray(prezzi, dtype=float)
  if prezzi_arr.size == 0:
    raise ValueError("Input non valido")
  df_prezzi = pd.Series(prezzi_arr)
  return df_prezzi.pct_change(fill_method=None).dropna()



def max_drawdown(rend):
  '''
  Calcola il massimo drawdown storico basato sui rendimenti frazionari cumulati.

  Parametri:
  ----------
  rend : pd.DataFrame o pd.Series
      I rendimenti frazionari storici.

  Ritorna:
  -------
  float o pd.Series
      Il valore del massimo drawdown (valore negativo o zero).
  '''
  if not isinstance(rend, (pd.DataFrame, pd.Series)):
    raise ValueError("Input non valido")

  v = (1 + rend).cumprod()
  dd = v / v.cummax() - 1
  return dd.min()

def var_storico(rend, livello=0.95):
  '''
  Calcola il Value at Risk (VaR) storico a un determinato livello di confidenza.

  Parametri:
  ----------
  rend : pd.Series
      La serie storica dei rendimenti frazionari.
  livello : float, opzionale
      Il livello di confidenza (default: 0.95 per il 95%).

  Ritorna:
  -------
  float
      La perdita massima attesa espressa come valore positivo (rendimento negativo invertito di segno).
  '''
  perdita=-rend.quantile(1-livello)
  return perdita

def statistiche_annue(rend, pesi):
  '''
  Calcola il rendimento annuo, la volatilità annua, il rapporto rendimento/volatilità,
  il massimo drawdown e il Value at Risk al 95% del portafoglio.

  Parametri:
  ----------
  rend : pd.DataFrame
      DataFrame contenente i rendimenti frazionari storici degli asset.
  pesi : array-like
      Pesi dei singoli asset nel portafoglio. La somma deve essere pari a 1.

  Ritorna:
  -------
  Dizionario
      Dict contenente le metriche aggregate di portafoglio (mdd, var95, rend_annuo, vol_annua, rapporto).
  '''
  if not isinstance(rend, pd.DataFrame):
    raise ValueError("Input non valido")

  if not isinstance(pesi, np.ndarray):
    pesi = np.asarray(pesi, dtype=float)

  if not np.isclose(pesi.sum(), 1.0):
    raise ValueError("I pesi non sommano a 1")

  if not len(pesi) == len(rend.columns):
    raise ValueError("Numero di pesi non valido")

  rend_port = (rend * pesi).sum(axis=1)
  vol_annua = rend_port.std(ddof=1) * np.sqrt(252)
  rend_annuo_portafoglio = rend_port.mean() * 252
  rapporto_rendimento_volatilita = rend_annuo_portafoglio / vol_annua
  mdd = max_drawdown(rend_port)
  var95 = var_storico(rend_port)

  risultati = {
      "mdd": mdd,
      "var95": var95,
      "rend_annuo": rend_annuo_portafoglio,
      "vol_annua": vol_annua,
      "rapporto": rapporto_rendimento_volatilita
  }
  return risultati

def carica_prezzi(file_per_asset, colonna="Close"):
  '''
  Carica i prezzi storici da file CSV per diversi asset.

  Parametri:
  ----------
  file_per_asset : dict
      Dizionario che mappa il nome dell'asset al percorso del rispettivo file CSV.
  colonna : str, opzionale
      Il nome della colonna del CSV da utilizzare per i prezzi (default: "Close").


  Ritorna:
  -------
  pd.DataFrame
      Un DataFrame contenente i prezzi storici di ciascun asset con le date come indice ordinato.
  '''
  if not isinstance(file_per_asset, dict) or not file_per_asset:
    raise ValueError("Input non valido")
  serie_prezzi = {}
  for asset, f in file_per_asset.items():
    df_temp = pd.read_csv(f, index_col=0, parse_dates=True).sort_index(ascending=True)
    if colonna not in df_temp.columns:
      raise ValueError("Input non valido")
    serie_prezzi[asset] = df_temp[colonna]
  return pd.DataFrame(serie_prezzi)

def correlazioni(rend):
  '''
  Calcola la matrice di correlazione lineare di Pearson tra i rendimenti degli asset.

  Parametri:
  ----------
  rend : pd.DataFrame
      DataFrame contenente i rendimenti storici degli asset.

  Ritorna:
  -------
  pd.DataFrame
      Matrice quadrata simmetrica contenente i coefficienti di correlazione tra gli asset.
  '''
  if not isinstance(rend, pd.DataFrame):
    raise ValueError("Input non valido")
  return rend.corr()
