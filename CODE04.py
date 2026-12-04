import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Create sample dataset with missing values and categorical columns
df = pd.DataFrame({
    "date": pd.date_range("2026-01-01", periods=6, freq="D"),
    "age": [25.0, np.nan, 35.0, 40.0, 120.0, np.nan],
    "salary": [50000.0, 54000.0, np.nan, 62000.0, np.nan, 70000.0],
    "sensor_temp": [22.1, np.nan, np.nan, 24.5, 25.0, np.nan],
    "city": ["Mysuru", "Bengaluru", "Mysuru", np.nan, "Chennai", "Bengaluru"],
    "education": ["High School", "Bachelor", "Master", "Bachelor", "PhD", np.nan],
})

# 2. Imputation: Mean, Median, and Forward Fill
df_clean = df.copy()
df_clean["age_mean"] = df_clean["age"].fillna(df_clean["age"].mean())
df_clean["salary_median"] = df_clean["salary"].fillna(df_clean["salary"].median())
df_clean["sensor_temp_ffill"] = df_clean["sensor_temp"].ffill()

df_clean["city"] = df_clean["city"].fillna("Unknown")
df_clean["education"] = df_clean["education"].fillna("Bachelor")

# 3. Encoding Categorical Variables
education_map = {"High School": 0.0, "Bachelor": 1.0, "Master": 2.0, "PhD": 3.0}
df_clean["education_encoded"] = df_clean["education"].map(education_map)

city_dummies = pd.get_dummies(df_clean["city"], prefix="city", dtype=float)

final_df = pd.concat(
    [
        df_clean[["date", "age_mean", "salary_median", "sensor_temp_ffill", "education_encoded"]],
        city_dummies,
    ],
    axis=1,
)

print("--- Final Preprocessed DataFrame ---")
print(final_df)

# 4. Plot Graphs
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Left chart: Imputed sensor_temp and age_mean over dates
axes[0].plot(final_df["date"], final_df["sensor_temp_ffill"], marker="o", label="sensor_temp (ffill)")
axes[0].plot(final_df["date"], final_df["age_mean"], marker="s", label="age (mean imputed)")
axes[0].set_title("Imputed Numeric Features Over Time")
axes[0].set_xlabel("Date")
axes[0].set_ylabel("Value")
axes[0].tick_params(axis="x", rotation=25)
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

# Right chart: Encoded education rank per row
axes[1].bar(final_df["date"].dt.strftime("%m-%d"), final_df["education_encoded"], color="#2b6cb0")
axes[1].set_title("Ordinal Encoded Education Level")
axes[1].set_xlabel("Date (MM-DD)")
axes[1].set_ylabel("Rank (0=HS, 1=Bach, 2=Master, 3=PhD)")
axes[1].set_yticks([0, 1, 2, 3])
axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()