
import os
import shutil
from src.config import UPLOAD_DIR

def clear_previous_data():
    if os.path.exists(UPLOAD_DIR):
        shutil.rmtree(UPLOAD_DIR)
    os.makedirs(UPLOAD_DIR, exist_ok=True)



