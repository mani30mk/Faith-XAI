
import os
import shutil
import pandas as pd

def load_data():
    """
    Loads the Home Credit Default Risk dataset.
    Checks locally first, then attempts to download from KaggleHub.
    """
    # Check for local file in the project directory first
    local_project_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "application_train.csv")
    kaggle_path = "../input/home-credit-default-risk/application_train.csv"
    
    if os.path.exists(local_project_path):
        print(f"Loading dataset from: {local_project_path}")
        df = pd.read_csv(local_project_path)
    else:
        print("Dataset not found locally. Downloading from KaggleHub...")
        # Using a mirror or the main competition dataset if available via API
        # Fallback to a known mirror for 'home-credit-default-risk' 
        import kagglehub
        path = kagglehub.dataset_download("msojka/home-credit-default-risk")
        target_path = "/content/loan"
        if not os.path.exists(target_path):
            try:
                shutil.copytree(path, target_path)
            except FileExistsError:
                 pass # Already exists

        final_csv_path = f"{target_path}/application_train.csv"
        # If we downloaded but the csv is not there or path is different, we might need adjustments
        # assuming structure is predictable
        df = pd.read_csv(final_csv_path)

    print("Original Shape:", df.shape)
    return df
