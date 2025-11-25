import pandas as pd

def main():
    input_file = '401k.csv'
    output_file = '401k_cleaned.csv'
    percentile_cut = 0.025  # Cut top 2.5% and bottom 2.5% -> Keep middle 95%

    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print(f"Error: Could not find {input_file}")
        return

    original_count = len(df)
    print(f"Original observation count: {original_count}")

    lower_bound = df['tw'].quantile(percentile_cut)
    upper_bound = df['tw'].quantile(1 - percentile_cut)

    print(f"\nLimits:")
    print(f"Lower Wealth Limit ({percentile_cut*100}th percentile): ${lower_bound:,.2f}")
    print(f"Upper Wealth Limit ({(1-percentile_cut)*100}th percentile): ${upper_bound:,.2f}")

    mask = (df['tw'] >= lower_bound) & (df['tw'] <= upper_bound)
    df_clean = df[mask]

    new_count = len(df_clean)
    removed_count = original_count - new_count

    print(f"\nResults:")
    print(f"Observations kept:     {new_count}")
    print(f"Observations removed:  {removed_count} ({removed_count/original_count:.2%})")
    print(f"Remaining Wealth Range: ${df_clean['tw'].min():,.2f} to ${df_clean['tw'].max():,.2f}")

    # Save
    df_clean.to_csv(output_file, index=False)
    print(f"\nSaved to {output_file}")

if __name__ == "__main__":
    main()
