import numpy as np
import pandas as pd

# Reproducibility
np.random.seed(2026)

# Sample Size
n = 350

# --------------------------------------------------
# LATENT VARIABLES
# --------------------------------------------------

# Training Quality (Exogenous)
TQ = np.random.normal(0, 1, n)

# Mental Toughness
MT = 0.72 * TQ + np.random.normal(0, 0.60, n)

# Athlete Performance
AP = 0.35 * TQ + 0.55 * MT + np.random.normal(0, 0.55, n)

# --------------------------------------------------
# FUNCTION TO GENERATE ITEMS
# --------------------------------------------------

def generate_items(latent, prefix, n_items=5):
    items = {}

    loadings = [0.88, 0.85, 0.83, 0.81, 0.79]

    for i in range(n_items):
        error = np.random.normal(
            0,
            np.sqrt(1 - loadings[i]**2),
            len(latent)
        )

        item = loadings[i] * latent + error

        # Convert to Likert 1-5
        item = pd.qcut(
            item,
            q=5,
            labels=[1,2,3,4,5]
        )

        items[f"{prefix}{i+1}"] = item.astype(int)

    return pd.DataFrame(items)

# --------------------------------------------------
# GENERATE CONSTRUCTS
# --------------------------------------------------

TQ_items = generate_items(TQ, "TQ")
MT_items = generate_items(MT, "MT")
AP_items = generate_items(AP, "AP")

# --------------------------------------------------
# DEMOGRAPHICS
# --------------------------------------------------

gender = np.random.choice(
    ["Male", "Female", "Other"],
    size=n,
    p=[0.55, 0.40, 0.05]
)

age = np.random.choice(
    ["Below 18", "18-20", "21-23", "24-26", "Above 26"],
    size=n,
    p=[0.10,0.30,0.35,0.15,0.10]
)

sport_type = np.random.choice(
    ["Individual Sport","Team Sport"],
    size=n,
    p=[0.45,0.55]
)

competition = np.random.choice(
    ["University","District","State",
     "National","International"],
    size=n,
    p=[0.35,0.25,0.20,0.15,0.05]
)

experience = np.random.choice(
    ["Less than 1 Year",
     "1-3 Years",
     "4-6 Years",
     "More than 6 Years"],
    size=n,
    p=[0.10,0.35,0.30,0.25]
)

frequency = np.random.choice(
    ["1-2 Days",
     "3-4 Days",
     "5-6 Days",
     "Daily"],
    size=n,
    p=[0.10,0.30,0.35,0.25]
)

duration = np.random.choice(
    ["Less than 1 Hour",
     "1-2 Hours",
     "2-3 Hours",
     "More than 3 Hours"],
    size=n,
    p=[0.15,0.40,0.30,0.15]
)

demo = pd.DataFrame({
    "Gender": gender,
    "Age": age,
    "SportType": sport_type,
    "CompetitionLevel": competition,
    "Experience": experience,
    "TrainingFrequency": frequency,
    "TrainingDuration": duration
})

# --------------------------------------------------
# FINAL DATASET
# --------------------------------------------------

df = pd.concat([
    demo,
    TQ_items,
    MT_items,
    AP_items
], axis=1)

# Save
df.to_csv(
    "Athlete_Performance_Mediation_Dataset.csv",
    index=False
)

print(df.head())
print("\nDataset saved successfully.")