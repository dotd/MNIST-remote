import os

PACKAGE_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))  # This is your Project Root
PROJECT_ROOT_DIR = os.path.dirname(PACKAGE_ROOT_DIR)
DATA_FOLDER = f"{PROJECT_ROOT_DIR}/data/"
MODELS_FOLDER = f"{PROJECT_ROOT_DIR}/models/"
LOGS_FOLDER = f"{PROJECT_ROOT_DIR}/logs/"
