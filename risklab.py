import numpy as np
import pandas as pd

def calcola_rendimenti(prezzi):
    '''
    Calculates percentage returns expressed as a decimal fraction from a series, dataframe, or array-like of prices.
    Parameters:
    ----------
    prezzi : pd.Series or pd.DataFrame or array-like
    The historical prices of the assets.
    Returns:
    -------
    pd.Series or pd.DataFrame
    The percentage returns calculated as fractional change, with null rows dropped.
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
  Calculates the historical maximum drawdown based on cumulative fractional returns.

  Parameters:
  ----------
  rend : pd.DataFrame or pd.Series
      The historical fractional returns.

  Returns:
  -------
  float or pd.Series
      The maximum drawdown value (negative value or zero).
  '''
  if not isinstance(rend, (pd.DataFrame, pd.Series)):
    raise ValueError("Input non valido")

  v = (1 + rend).cumprod()
  dd = v / v.cummax() - 1
  return dd.min()

def var_storico(rend, livello=0.95):
  '''
  Calculates the historical Value at Risk (VaR) at a specified confidence level.

  Parameters:
  ----------
  rend : pd.Series
      The historical series of fractional returns.
  livello : float, optional
      The confidence level (default: 0.95 for 95% confidence).

  Returns:
  -------
  float
      The maximum expected loss expressed as a positive value (the negative return inverted in sign).
  '''
  perdita=-rend.quantile(1-livello)
  return perdita

def statistiche_annue(rend, pesi):
  '''
  Calculates the annualized return, annualized volatility, return/volatility ratio (Sharpe-like ratio),
  maximum drawdown, and 95% historical Value at Risk for the portfolio.

  Parameters:
  ----------
  rend : pd.DataFrame
      DataFrame containing historical fractional returns of the assets.
  pesi : array-like
      Weights of individual assets in the portfolio. The sum must be equal to 1.

  Returns:
  -------
  dict
      A dictionary containing the aggregated portfolio metrics (mdd, var95, rend_annuo, vol_annua, rapporto).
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
  Loads historical prices from CSV files for multiple assets.

  Parameters:
  ----------
  file_per_asset : dict
      Dictionary mapping asset names to their respective CSV file paths.
  colonna : str, optional
      The CSV column name to use for prices (default: "Close").

  Returns:
  -------
  pd.DataFrame
      A DataFrame containing historical prices of each asset with dates sorted in ascending order as the index.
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
  Calculates the Pearson linear correlation matrix between asset returns.

  Parameters:
  ----------
  rend : pd.DataFrame
      DataFrame containing historical returns of the assets.

  Returns:
  -------
  pd.DataFrame
      A symmetric square matrix containing correlation coefficients between the assets.
  '''
  if not isinstance(rend, pd.DataFrame):
    raise ValueError("Input non valido")
  return rend.corr()
