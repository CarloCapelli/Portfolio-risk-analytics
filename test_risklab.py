import pandas as pd
import numpy as np
import risklab
import importlib
importlib.reload(risklab)
from risklab import calcola_rendimenti, statistiche_annue, max_drawdown, correlazioni
import pytest


def test_calcola_rendimenti_1():
  prezzi = pd.Series([100.0, 110.0, 90.0])
  rend = calcola_rendimenti(prezzi)
  atteso = pd.Series([0.1, -0.18181818181818182], index=[1, 2])
  assert np.allclose(rend, atteso)

def test_calcola_rendimenti_2():
  with pytest.raises(ValueError):
    prezzi = pd.Series([], dtype=float)
    calcola_rendimenti(prezzi)

def test_max_drawdown_1():
  rend = pd.Series([0.1, -0.2, 0.05, 0.3])
  mdd = max_drawdown(rend)
  assert np.isclose(mdd, -0.20)

def test_statistiche_annue_1():
  rend = pd.DataFrame({
      'A': [0.12, 0.45, 0.12, -0.05],
      'B': [0.12, 0.30, 0.0, -0.15]
  })
  pesi = np.array([1.0, 0.0])
  stats = statistiche_annue(rend, pesi)
  assert np.isclose(stats["rend_annuo"], 40.32)
  assert np.isclose(stats["vol_annua"], 3.32228836797)
  assert np.isclose(stats["rapporto"], 12.1362132714)
  assert np.isclose(stats["mdd"], -0.05)
  assert np.isclose(stats["var95"], 0.0245)

def test_statistiche_annue_2():
  rend = pd.DataFrame({
      'A': [0.12, 0.45, 0.12, -0.05],
      'B': [0.12, 0.45, 0.12, -0.05]
    })
  pesi = np.array([0.5, 0.3, 0.2])
  with pytest.raises(ValueError):
    statistiche_annue(rend, pesi)

def test_statistiche_annue_3():
  rend = pd.DataFrame({
        "A": [0.12, 0.45, 0.12, -0.05],
        "B": [0.12, 0.45, 0.12, -0.05]
    })
  pesi = np.array([0.7, 0.6])
  with pytest.raises(ValueError):
    statistiche_annue(rend, pesi)

def test_correlazioni_1():
  a = np.array([0.01, -0.02, 0.03, 0.00])
  b = 2 * a
  c = -a
  rend = pd.DataFrame({
      'A': a,
      'B': b,
      'C': c
  })
  corr = correlazioni(rend)
  assert np.isclose(corr.loc['A','B'], 1.0)
  assert np.isclose(corr.loc['A','C'], -1.0)
