"""Download the Kaggle dataset (mlg-ulb/creditcardfraud) into data/creditcard.csv.

Usage: python -m src.fetch_data      (needs `pip install kagglehub` and a Kaggle login/API token)
"""
import shutil

from . import config as C


def main():
    import kagglehub
    path = kagglehub.dataset_download(C.KAGGLE_SLUG)
    C.DATA_DIR.mkdir(exist_ok=True)
    shutil.copy(f"{path}/creditcard.csv", C.RAW_CSV)
    print("saved", C.RAW_CSV)


if __name__ == "__main__":
    main()
