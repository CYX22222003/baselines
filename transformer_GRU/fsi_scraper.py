from pytrends.request import TrendReq
import pandas as pd
import time

pytrends = TrendReq(hl='en-US', tz=360)

# Google allows ONLY 5 keywords per request
kw_group1 = ["Crypto", "Cryptocurrency", "Bitcoin", "Ethereum", "BTC"]
kw_group2 = ["Bitcoin", "ETH"]  # include overlap keyword for scaling

timeframe = '2021-01-01 2026-01-01'


def fetch_trends(keywords):
    pytrends.build_payload(keywords, timeframe=timeframe)
    data = pytrends.interest_over_time()

    if 'isPartial' in data.columns:
        data = data.drop(columns=['isPartial'])

    return data


# ---- Fetch first group ----
data1 = fetch_trends(kw_group1)

time.sleep(5)  # prevent Google blocking

# ---- Fetch second group ----
data2 = fetch_trends(kw_group2)

# ---- Align second group using overlapping keyword (Bitcoin) ----
scale = data1["Bitcoin"].mean() / data2["Bitcoin"].mean()
data2_scaled = data2 * scale

# Remove duplicate Bitcoin column before merge
data2_scaled = data2_scaled.drop(columns=["Bitcoin"])

# Merge datasets
merged = pd.concat([data1, data2_scaled], axis=1)

# Convert index → column to get dates
merged = merged.reset_index()

# Save to CSV
merged.to_csv("google_trends_crypto_2021_2026.csv", index=False)

print("Saved successfully!")
print(merged.head())