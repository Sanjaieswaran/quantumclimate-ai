import pytest
import os
import pandas as pd
from src.data_sources.historical.nasa_power import NASAPowerDataSource
from src.data_sources.historical.era5 import ERA5DataSource

def test_nasa_power_authenticate():
    source = NASAPowerDataSource()
    assert source.authenticate() is True

def test_era5_authenticate_fails_without_key(monkeypatch):
    monkeypatch.setenv("CDSAPI_KEY", "")
    source = ERA5DataSource()
    assert source.authenticate() is False

def test_era5_raises_permission_error_on_download(monkeypatch):
    monkeypatch.setenv("CDSAPI_KEY", "")
    source = ERA5DataSource()
    with pytest.raises(PermissionError):
        source.download("india", "2023-01-01", "2023-01-02")
