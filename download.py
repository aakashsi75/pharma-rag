from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import boto3, requests
from botocore import UNSIGNED
from botocore.config import Config

N = 1000
TERM = "metformin AND open access[filter]"
WORKERS = 16

BUCKET = "pmc-oa-opendata"
s3 = boto3.client("s3", region_name="us-east-1",
                  config=Config(signature_version=UNSIGNED, max_pool_connections=WORKERS))

out = Path("data")
out.mkdir(exist_ok=True)


def download(i):
    if (out / f"PMC{i}.1.txt").exists():
        return "skipped"
    try:
        res = s3.list_objects_v2(Bucket=BUCKET, Prefix=f"PMC{i}.", Delimiter="/")
        folders = [p["Prefix"].rstrip("/") for p in res.get("CommonPrefixes", [])]
        if not folders:
            return "not found"
        latest = max(folders, key=lambda f: int(f.split(".")[1]))

        for key in (f"{latest}/{latest}.txt", f"metadata/{latest}.json"):
            s3.download_file(BUCKET, key, str(out / key.split("/")[-1]))
        return "done"
    except Exception as e:
        print(f"PMC{i} failed: {e}")
        return "failed"


start = time.time()

r = requests.get(
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
    params={"db": "pmc", "retmode": "json", "retmax": N, "term": TERM},
    timeout=30,
)
r.raise_for_status()
ids = r.json()["esearchresult"]["idlist"]
print(len(ids), "papers found")

with ThreadPoolExecutor(max_workers=WORKERS) as pool:
    results = list(pool.map(download, ids))

for status in ("done", "skipped", "not found", "failed"):
    print(status, results.count(status))
print(f"finished in {time.time() - start:.0f} seconds")