import json
import xml.etree.ElementTree as ET
from pathlib import Path

def text(el):
    return " ".join("".join(el.itertext()).split())

docs = []
for f in Path("data").glob("*.xml"):
    root = ET.parse(f).getroot()

    for sec in root.findall(".//abstract") + root.findall(".//body//sec"):
        heading = sec.findtext("title") or sec.tag
        body = "\n".join(text(p) for p in sec.findall("p"))
        if body:
            docs.append({"paper": f.stem, "section": heading, "text": body})

Path("data/sections.json").write_text(json.dumps(docs, indent=2), encoding="utf-8")
print(len(docs), "sections")