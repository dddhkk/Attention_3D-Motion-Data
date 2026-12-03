"""Package the new center-composite result, keeping earlier single-person results."""
from pathlib import Path
import json,zipfile,hashlib
ROOT=Path(__file__).resolve().parents[1]
def main():
 assert json.loads((ROOT/'results/validation.json').read_text())['status']=='PASS'
 files=[p for p in ROOT.rglob('*') if p.is_file() and not any(x in p.parts for x in ['work_chunks','__pycache__','.venv','.git'])]
 manifests={}
 for kind in ['package','python_code']:
  dest=ROOT.parent/f'attention_center_composite_{kind}.zip'
  selected=[p for p in files if kind=='package' or (p.relative_to(ROOT).parts[0]!='results' and p.suffix!='.mp4')]
  with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
   for p in selected:z.write(p,Path('attention_center_composite')/p.relative_to(ROOT))
  with zipfile.ZipFile(dest) as z:assert z.testzip() is None
  manifests[kind]={'filename':dest.name,'bytes':dest.stat().st_size,'files':len(selected),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
 (ROOT.parent/'attention_center_composite_manifest.json').write_text(json.dumps(manifests,indent=2),encoding='utf-8');print(json.dumps(manifests,indent=2))
if __name__=='__main__':main()
