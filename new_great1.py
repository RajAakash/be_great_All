#!/usr/bin/env python3
"""
Single-model GReaT runner for multiple CSVs (same schema)
- Trains ONCE on all CSVs combined
- Generates 1 synthetic row per CSV
"""

import os
import numpy as np
import pandas as pd
import torch
from be_great import GReaT

# ---------------- CONFIG ----------------
CSV_FILES = [
    "newData/laghosOutput.csv",
    "newData/miniViteOutput.csv",
    "newData/kripkeOutput.csv",
    "newData/sw4liteOutput.csv",
    "newData/TestDfftOutput.csv",
    "newData/XSBenchOutput.csv",
]

OUT_DIR = "synthetic_out"
os.makedirs(OUT_DIR, exist_ok=True)

MAX_TRAIN_ROWS_PER_FILE = 800   # fast
EPOCHS = 20000                     # fast
N_SAMPLES_PER_FILE = 1          # requested
MAX_TEXT_CHARS = 800

USE_GPU = torch.cuda.is_available()
print("CUDA:", USE_GPU)

# ---------------- LOAD + VERIFY SCHEMA ----------------
dfs = []
base_columns = None

for path in CSV_FILES:
    df = pd.read_csv(path)

    # Fill numeric NaNs
    #num_cols = df.select_dtypes(include=[np.number]).columns
    #df[num_cols] = df[num_cols].fillna(0)
    # Convert EVERYTHING to string (critical for stability)
    df = df.fillna("").astype(str)

    # Trim text columns
    txt_cols = df.select_dtypes(include=["object"]).columns
    for c in txt_cols:
        df[c] = df[c].astype(str).str.slice(0, MAX_TEXT_CHARS)

    # Subsample per file
    if len(df) > MAX_TRAIN_ROWS_PER_FILE:
        df = df.sample(MAX_TRAIN_ROWS_PER_FILE, random_state=42)

    # Schema check
    if base_columns is None:
        base_columns = df.columns.tolist()
    else:
        if df.columns.tolist() != base_columns:
            raise ValueError(f"Schema mismatch in {path}")

    dfs.append(df)

# Combine for training
train_df = pd.concat(dfs, ignore_index=True)

print(f"Training rows: {len(train_df)}")
print("Schema:", base_columns)

# ---------------- TRAIN ONCE ----------------
model = GReaT(
    llm="distilgpt2",
    epochs=EPOCHS,
    batch_size=16 if USE_GPU else 4,
    fp16=USE_GPU,
    dataloader_num_workers=2 if USE_GPU else 0,
    report_to=[],
)

model.fit(train_df)

# ---------------- GENERATE 7 OUTPUT FILES ----------------
for i in range(len(CSV_FILES)):
    print(f"Generating synthetic data for file {i+1}")

    synth = model.sample(
        n_samples=10,
        max_length=2000
    )

    synth = synth.reindex(columns=base_columns, fill_value=0)

    out_path = os.path.join(OUT_DIR, f"synthetic_file_{i+1}.csv")
    synth.to_csv(out_path, index=False)

    print(f"Wrote {out_path}")

print("\n Done: trained once, generated 7 CSV files.")

