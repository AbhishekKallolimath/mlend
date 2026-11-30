import pandas as pd

def handle_missing(data, strategy):
    data = pd.Series(data)

    if strategy == "mean":
        value = data.mean()
    elif strategy == "median":
        value = data.median()
    elif strategy == "mode":
        value = data.mode()[0]
    elif strategy == "ffill":
        return data.ffill()
    elif strategy == "bfill":
        return data.bfill()
    else:
        raise ValueError("Invalid strategy")

    return data.fillna(value)


data = [20, 30, None, 40, None, 50]

print("Original Data:")
print(data)

cleaned = handle_missing(data, "mean")

print("\nCleaned Data:")
print(cleaned)