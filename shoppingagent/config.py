# config.py
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv(r"D:\Univ\shoppingAgent\.env")

# API Keys
KIMI_API_KEY = os.getenv("KIMI_API_KEY")

# Paths
DATA_PRODUCT_PATH = r"D:\Univ\shoppingAgent\data\products.db"
DATA_TEXT_PATH = r"D:\Univ\shoppingAgent\data\policy.txt"


# product search
MAX_RETRIES=3