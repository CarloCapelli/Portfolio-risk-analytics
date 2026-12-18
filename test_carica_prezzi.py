import pandas as pd
import numpy as np
import importlib
import risklab
importlib.reload(risklab)
from risklab import carica_prezzi, calcola_rendimenti
import pytest

def test_carica_prezzi_1(tmp_path):
  f = tmp_path / "a.csv"
  pd.DataFrame({'Close': [12,11,8,15]}, index=pd.to_datetime(['2020-12-12','2020-12-13','2020-12-17','2020-12-31'])).to_csv(f, index_label='data')
  f1 = tmp_path / "b.csv"
  pd.DataFrame({'Close': [14,11,21,13]}, index=pd.to_datetime(['2020-12-31','2020-12-17','2020-12-13','2020-12-12'])).to_csv(f1, index_label='data')

  file_per_asset_test_1={
      "a": str(f),
      "b": str(f1)
  }
  risultato_test_1=carica_prezzi(file_per_asset_test_1)
  assert isinstance(risultato_test_1,pd.DataFrame)
  assert np.isclose(risultato_test_1.loc['2020-12-12', 'a'], 12.0)
  assert np.isclose(risultato_test_1.loc['2020-12-31', 'b'], 14.0)

def test_carica_prezzi_2(tmp_path):
  f2= tmp_path / "c.csv"
  pd.DataFrame({'Open': [10,20,30]}, index=pd.to_datetime(['2020-10-10','2020-10-18','2020-10-31'])).to_csv(f2, index_label='data')
  with pytest.raises(ValueError):
    carica_prezzi({"c": str(f2)})

def test_carica_prezzi_3(tmp_path):
  with pytest.raises(FileNotFoundError):
    carica_prezzi({"d": "non_esistente.csv"})

def test_carica_prezzi_4(tmp_path):
  f3= tmp_path / "d.csv"
  pd.DataFrame({'Close': [10,20,30]}, index=pd.to_datetime(['2020-10-10','2020-10-18','2020-10-31'])).to_csv(f3, index_label='data')
  f4= tmp_path / "e.csv"
  pd.DataFrame({'Close': [10,20]}, index=pd.to_datetime(['2020-10-10','2020-10-18'])).to_csv(f4, index_label='data')
  file_per_asset_test_4={
      "d": str(f3),
      "e": str(f4)
  }
  risultato_test_4=carica_prezzi(file_per_asset_test_4)
  assert isinstance(risultato_test_4,pd.DataFrame)
  assert pd.isna(risultato_test_4.loc['2020-10-31', 'e'])
  rend_test_4=calcola_rendimenti(risultato_test_4)
  assert not rend_test_4.isna().any().any()
