import os
from pathlib import Path

# set before app.py is imported, so /index does not read the full collection
os.environ["COLLECTION_PATH"] = str(Path(__file__).with_name("sample.trec"))
