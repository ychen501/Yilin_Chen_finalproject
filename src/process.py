"""Data cleaning and merging across three sources."""

import pandas as pd
from config import (MIN_PRICE, MAX_PRICE, MIN_YEAR, MAX_YEAR,
                    MAX_ODOMETER, SAMPLE_SIZE, RANDOM_STATE)


def clean_craigslist(df):
    # Drop missing key fields
    df = df.dropna(subset=["manufacturer", "model", "year"])

    # Filter out unrealistic values
    df = df[(df["price"] >= MIN_PRICE) & (df["price"] <= MAX_PRICE)]
    df = df[(df["year"] >= MIN_YEAR) & (df["year"] <= MAX_YEAR)]
    df = df[df["odometer"].isna() | (df["odometer"] <= MAX_ODOMETER)]

    # Standardization
    df = df.copy()
    df["manufacturer"] = df["manufacturer"].str.lower().str.strip()
    df["model"] = df["model"].str.lower().str.strip()

    df["year"] = df["year"].astype(int)

    df = df.rename(columns={"manufacturer": "make"})

    if len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"Cleaned Craigslist: {len(df)} rows")
    return df


def clean_epa(df):
    df = df.copy()
    df["make"] = df["make"].str.lower().str.strip()
    df["model"] = df["model"].str.lower().str.strip()
    df["year"] = df["year"].astype(int)

    # Add base model
    df["model_base"] = (df["model"]
                        .str.split()
                        .str[0]
                        .str.replace("-", "", regex=False))

    df = df.groupby(["make", "model_base", "year"], as_index=False).agg({
        "comb08": "mean",
        "VClass": "first",
        "fuelType": "first",
    })

    print(f"Cleaned EPA: {len(df)} rows (after aggregating by make+model_base+year)")
    return df


def clean_nhtsa(df):
    df = df.copy()
    df["make"] = df["make"].str.lower().str.strip()
    df["model"] = df["model"].str.lower().str.strip()

    #Add base model
    df["model_base"] = (df["model"]
                        .str.split()
                        .str[0]
                        .str.replace("-", "", regex=False))

    df = df.drop_duplicates(subset=["make", "model_base"], keep="first")

    print(f"Cleaned NHTSA: {len(df)} rows (after deduplicating by make+model_base)")
    return df


# AI generated: extract base model name to handle messy Craigslist listings
# (e.g. "camry le" -> "camry", "civic ex-l" -> "civic") so they can match
# the standardized model names in EPA and NHTSA
def add_base_model(df):
    df = df.copy()
    # Take first word of model, lowercased, stripped of hyphens
    df["model_base"] = (df["model"]
                        .str.split()
                        .str[0]
                        .str.replace("-", "", regex=False))
    return df


def clean_and_merge(craigslist_df, epa_df, nhtsa_df):
    # Clean each source (EPA and NHTSA now produce deduplicated model_base rows)
    craigslist_df = clean_craigslist(craigslist_df)
    epa_df = clean_epa(epa_df)
    nhtsa_df = clean_nhtsa(nhtsa_df)

    # Add base model to Craigslist (EPA and NHTSA already have it)
    craigslist_df = add_base_model(craigslist_df)

    # Drop original 'model' column from EPA and NHTSA to avoid _x/_y suffixes
    epa_for_merge = epa_df  # no 'model' column after groupby
    nhtsa_for_merge = nhtsa_df.drop(columns=["model"])

    # Merge Craigslist + EPA on make + model_base + year
    df = craigslist_df.merge(
        epa_for_merge,
        on=["make", "model_base", "year"],
        how="left"
    )
    epa_matched = df["comb08"].notna().sum()
    print(f"After EPA merge: {len(df)} rows ({epa_matched} matched with fuel data)")

    # Merge NHTSA on make + model_base
    df = df.merge(
        nhtsa_for_merge,
        on=["make", "model_base"],
        how="left"
    )
    nhtsa_matched = df["make_id"].notna().sum()
    print(f"After NHTSA merge: {len(df)} rows ({nhtsa_matched} matched with NHTSA)")

    # Drop helper column
    df = df.drop(columns=["model_base"])

    # Save merged data for inspection and reuse
    df.to_csv("../data/merged_cars.csv", index=False)
    print(f"Saved merged data to ../data/merged_cars.csv")

    return df
