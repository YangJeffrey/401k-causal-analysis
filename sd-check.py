import pandas as pd
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.dataset)
    except FileNotFoundError:
        return

    std_dev = df['tw'].std()
    mean_val = df['tw'].mean()

    print(f"Mean: ${mean_val:,.2f}")
    print(f"Standard Deviation: ${std_dev:,.2f}")

if __name__ == "__main__":
    main()
