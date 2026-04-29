# AI generated: unit tests for data loading functions in load.py.

import os
import tempfile
import unittest
import pandas as pd
from load import load_craigslist, load_epa, fetch_nhtsa_models
from config import CRAIGSLIST_KEEP_COLS, EPA_KEEP_COLS


class TestLoadFunctions(unittest.TestCase):

    def test_load_craigslist_basic(self):
        """load_craigslist returns a DataFrame with only the columns listed in CRAIGSLIST_KEEP_COLS."""
        # Build a fake Craigslist CSV with extra columns that should be dropped
        fake_data = {
            "id": [1, 2, 3],
            "url": ["a", "b", "c"],
            "price": [5000, 10000, 15000],
            "year": [2010, 2015, 2020],
            "manufacturer": ["toyota", "ford", "honda"],
            "model": ["camry", "f150", "civic"],
            "odometer": [100000, 50000, 30000],
            "fuel": ["gas", "gas", "gas"],
            "transmission": ["automatic", "automatic", "manual"],
            "drive": ["fwd", "rwd", "fwd"],
            "type": ["sedan", "truck", "sedan"],
            "state": ["ca", "tx", "ny"],
            "extra_col": ["x", "y", "z"],
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            pd.DataFrame(fake_data).to_csv(f.name, index=False)
            tmp_path = f.name

        try:
            df = load_craigslist(tmp_path)
            # Should keep exactly the columns from CRAIGSLIST_KEEP_COLS
            self.assertEqual(set(df.columns), set(CRAIGSLIST_KEEP_COLS))
            self.assertEqual(len(df), 3)
        finally:
            os.unlink(tmp_path)

    def test_load_epa_basic(self):
        """load_epa returns a DataFrame with only the columns listed in EPA_KEEP_COLS."""
        fake_data = {
            "make": ["toyota", "ford", "honda"],
            "model": ["camry", "f150", "civic"],
            "year": [2010, 2015, 2020],
            "comb08": [28, 18, 32],
            "VClass": ["Midsize", "Pickup", "Compact"],
            "fuelType": ["Regular", "Regular", "Regular"],
            "extra_col": ["x", "y", "z"],
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            pd.DataFrame(fake_data).to_csv(f.name, index=False)
            tmp_path = f.name

        try:
            df = load_epa(tmp_path)
            self.assertEqual(set(df.columns), set(EPA_KEEP_COLS))
            self.assertEqual(len(df), 3)
        finally:
            os.unlink(tmp_path)

    def test_fetch_nhtsa_uses_cache(self):
        """fetch_nhtsa_models reads from cache CSV if path exists, without calling the API."""
        # Create a fake cached NHTSA CSV
        fake_cache = pd.DataFrame({
            "make_id": [1, 2],
            "make": ["Toyota", "Honda"],
            "model_id": [10, 20],
            "model": ["Camry", "Civic"],
        })
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            fake_cache.to_csv(f.name, index=False)
            tmp_path = f.name

        try:
            # Pass a makes list that we'd never want to actually fetch
            # If the cache branch works, this list is ignored
            df = fetch_nhtsa_models(tmp_path, ["FakeMake"])
            self.assertEqual(len(df), 2)
            self.assertIn("make", df.columns)
            self.assertIn("model", df.columns)
        finally:
            os.unlink(tmp_path)


if __name__ == "__main__":
    unittest.main()
