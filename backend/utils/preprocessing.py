import pandas as pd
import os
import re

# Get the backend directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset folder
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")

# Processed dataset folder
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def discover_season_files(data_dir):
    """Find and chronologically sort all season CSV files (e.g. 2020-21.csv)."""
    pattern = re.compile(r"^\d{4}-\d{2}\.csv$")
    files = [
        f for f in os.listdir(data_dir)
        if pattern.match(f)
    ]
    return sorted(files)


def load_and_preprocess():
    seasons = discover_season_files(DATA_DIR)
    dataframes = []

    print("Loading football datasets...\n")

    for file in seasons:
        file_path = os.path.join(DATA_DIR, file)

        if os.path.exists(file_path):
            # utf-8-sig strips UTF-8 BOM so 'Div' never duplicates as 'ï»¿Div'
            df = pd.read_csv(file_path, encoding="utf-8-sig")

            # Clean stray whitespace from column names
            df.columns = [str(col).strip() for col in df.columns]

            # Drop any duplicate columns that might exist within a raw CSV
            df = df.loc[:, ~df.columns.duplicated()]

            df["Season"] = file.replace(".csv", "")
            dataframes.append(df)

            print(f"Loaded: {file} | Matches: {len(df)}")
        else:
            print(f"File not found: {file}")

    if not dataframes:
        raise ValueError("No datasets were loaded. Check your CSV files.")

    matches = pd.concat(dataframes, ignore_index=True)

    # Remove any accidental BOM artifact columns if present
    bom_cols = [c for c in matches.columns if "\ufeff" in c or "ï»¿" in c]
    if bom_cols:
        matches.drop(columns=bom_cols, inplace=True)

    print("\nTotal raw matches:", len(matches))

    required_columns = [
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in matches.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Remove rows without match results
    matches.dropna(subset=required_columns, inplace=True)

    # Normalize team names
    matches["HomeTeam"] = matches["HomeTeam"].astype(str).str.strip()
    matches["AwayTeam"] = matches["AwayTeam"].astype(str).str.strip()

    # Keep only valid full-time results
    matches["FTR"] = matches["FTR"].astype(str).str.strip()
    matches = matches[matches["FTR"].isin(["H", "D", "A"])].copy()

    # Convert Date (football-data.co.uk uses DD/MM/YYYY)
    matches["Date"] = pd.to_datetime(
        matches["Date"],
        dayfirst=True,
        errors="coerce"
    )
    matches.dropna(subset=["Date"], inplace=True)

    # Sort chronologically by Date and Time (default 15:00 if Time missing)
    time_series = (
        matches["Time"].fillna("15:00").astype(str).str.strip()
        if "Time" in matches.columns
        else pd.Series("15:00", index=matches.index)
    )
    matches["_Kickoff"] = pd.to_datetime(
        matches["Date"].dt.strftime("%Y-%m-%d") + " " + time_series,
        errors="coerce"
    )
    matches = matches.sort_values(
        by=["_Kickoff", "HomeTeam", "AwayTeam"]
    ).drop(columns=["_Kickoff"]).reset_index(drop=True)

    # Deduplicate matches on exact Date + HomeTeam + AwayTeam
    before_dedup = len(matches)
    matches = matches.drop_duplicates(
        subset=["Date", "HomeTeam", "AwayTeam"],
        keep="last"
    ).reset_index(drop=True)
    if before_dedup != len(matches):
        print(f"Removed {before_dedup - len(matches)} duplicate match rows.")

    # Format Date cleanly as YYYY-MM-DD
    matches["Date"] = matches["Date"].dt.strftime("%Y-%m-%d")

    # Create target variable: H = Home Win, D = Draw, A = Away Win
    matches["Target"] = matches["FTR"]

    print("\nProcessed matches:", len(matches))
    print("Seasons:", sorted(matches["Season"].unique().tolist()))
    print("Date range:", matches["Date"].min(), "to", matches["Date"].max())

    print("\nMatch result distribution:")
    print(matches["Target"].value_counts())

    output_path = os.path.join(OUTPUT_DIR, "matches.csv")
    matches.to_csv(output_path, index=False, encoding="utf-8")

    print("\nPreprocessing completed successfully!")
    print("Saved dataset:", output_path)
    return matches


if __name__ == "__main__":
    load_and_preprocess()