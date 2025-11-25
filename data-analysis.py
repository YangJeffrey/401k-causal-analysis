import pandas as pd
import matplotlib.pyplot as plt
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=float, default=0.975)
    args = parser.parse_args()

    try:
        df = pd.read_csv('401k.csv')
    except FileNotFoundError:
        return

    plt.figure(figsize=(12, 8))

    limit_percentile = args.limit
    upper_limit = df['tw'].quantile(limit_percentile)
    lower_limit = df['tw'].quantile(1 - limit_percentile)

    plt.hist(df['tw'], bins=400, range=(lower_limit, upper_limit), color='blue', alpha=0.7, edgecolor='black')

    plt.title(f'Distribution of Total Wealth (tw)\nRange: {100*(1-limit_percentile):.1f}th - {100*limit_percentile:.1f}th Percentile')
    plt.xlabel('Total Wealth ($)')
    plt.ylabel('Number of Households')
    plt.xlim(left=lower_limit, right=upper_limit)
    plt.axvline(0, color='red', linewidth=1, linestyle='--', label='Zero Wealth')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
