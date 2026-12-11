from pathlib import Path
import boto3, requests
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "pmc-oa-opendata"
s3 = boto3.client("s3", region_name="us-east-1",
                  config=Config(signature_version=UNSIGNED))

# 1. find 20 open access papers on a topic
r = requests.get(
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
    params={"db": "pmc", "retmode": "json", "retmax": 20,
            "term": "metformin[title] AND mechanism[title] AND open access[filter]"},
    timeout=30,
)
r.raise_for_status()
ids = r.json()["esearchresult"]["idlist"]

out = Path("data")
out.mkdir(exist_ok=True)

for i in ids:
    # 2. each paper is stored in a folder like PMC123.1/
    res = s3.list_objects_v2(Bucket=BUCKET, Prefix=f"PMC{i}.", Delimiter="/")
    folders = [p["Prefix"].rstrip("/") for p in res.get("CommonPrefixes", [])]
    if not folders:
        print(f"PMC{i}: not found")
        continue
    latest = max(folders, key=lambda f: int(f.split(".")[1]))

    # 3. download text, XML and metadata
    for key in (f"{latest}/{latest}.txt", f"{latest}/{latest}.xml",
                f"metadata/{latest}.json"):
        try:
            s3.download_file(BUCKET, key, str(out / key.split("/")[-1]))
        except Exception as e:
            print(f"failed {key}: {e}")
    print("done", latest)