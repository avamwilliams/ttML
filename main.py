import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import numpy as np

#loads the csv
df = pd.read_csv("mock_rover_sustainability_data.csv", parse_dates=["timestamp"])

#checks if data is corrupted
df.info()
df.describe()

#separates columns
non_numeric_cols = ["timestamp"]
numeric_cols = df.select_dtypes(include="number").columns



#removes extreme outliers
def remove_outliers_iqr(df, columns, k=1.5):
    filtered_df = df.copy()
    for col in columns:
        Q1 = filtered_df[col].quantile(0.25)
        Q3 = filtered_df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - k * IQR
        upper = Q3 + k * IQR

        filtered_df = filtered_df[
            (filtered_df[col] >= lower) &
            (filtered_df[col] <= upper)
        ]
    return filtered_df

#apply removing extreme outliers to numeric features only (not time stamps)
df_clean = remove_outliers_iqr(df, numeric_cols)

print(f"Rows before: {len(df)}, after: {len(df_clean)}")



#normalzies features using minmax scaling
#(making every value between 0 and 1)
scaler = MinMaxScaler()

df_scaled = df_clean.copy()
df_scaled[numeric_cols] = scaler.fit_transform(df_clean[numeric_cols])


#tests if scaling worked (all cols are between 0 and 1)
assert np.all(df_scaled[numeric_cols].min() >= -1e-9)
assert np.all(df_scaled[numeric_cols].max() <= 1 + 1e-9)

print("Scaling Test Passed!!")
