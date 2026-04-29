import os
import time
import requests
import pandas as pd
from config import (CRAIGSLIST_KEEP_COLS, EPA_KEEP_COLS,
                    NHTSA_BASE_URL, NHTSA_MODELS_ENDPOINT, API_SLEEP)


def load_craigslist(path):
    df = pd.read_csv(path, usecols=CRAIGSLIST_KEEP_COLS, low_memory=False)
    print(f"Loaded Craigslist: {len(df)} rows, {len(df.columns)} columns")
    return df


def load_epa(path):
    df = pd.read_csv(path, usecols=EPA_KEEP_COLS)
    print(f"Loaded EPA: {len(df)} rows, {len(df.columns)} columns")
    return df


# AI generated: fetch model lists from the NHTSA vPIC API for a list of makes,
# with a CSV cache to avoid re-querying the API on subsequent runs.
def fetch_nhtsa_models(path, makes):
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"Loaded NHTSA from cache: {len(df)} rows")
        return df

    print(f"Fetching NHTSA data from API for {len(makes)} makes...")
    rows = []
    for make in makes:
        url = NHTSA_BASE_URL + NHTSA_MODELS_ENDPOINT.format(make=make)
        response = requests.get(url, timeout=10)
        data = response.json()
        for item in data["Results"]:
            rows.append({
                "make_id": item["Make_ID"],
                "make": item["Make_Name"],
                "model_id": item["Model_ID"],
                "model": item["Model_Name"],
            })
        print(f"  {make}: {data['Count']} models")
        time.sleep(API_SLEEP)

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"Saved NHTSA cache to {path}: {len(df)} rows")
    return df
