"""Metadata-only inventory for the RTRK archive. Python 3.9+, no dependencies.
No audio/model download. Candidate selection is not a frozen evaluation split.
"""
import argparse, csv, hashlib, json, math, re, unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import Request, urlopen

REPO = 'rtrk/kazakh-traditional-audio'
BASE = 'https://huggingface.co'
SEED = 'kazakh-pilot-v1-20261212'
GROUPS = {'kui': 'küy', 'zhyr_terme': 'zhyr/terme', 'an_kompozitor': 'folk/composed songs', 'besik': 'lullabies', 'retro': 'retro'}
EXCLUDED = {'ertegi'}
AUDIO = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}
CAP = 12
LIMIT = 16 * 1024**2

def digest(x): return hashlib.sha256(x).hexdigest()
def get(url):
    if urlsplit(url).scheme != 'https' or urlsplit(url).hostname != 'huggingface.co':
        raise ValueError(f'Unexpected metadata URL: {url}')
    with urlopen(Request(url, headers={'User-Agent':'KazakhMusicCapstoneMetadata/1.0'}), timeout=60) as r:
        data = r.read(LIMIT+1)
        if len(data)>LIMIT: raise ValueError('Metadata response exceeded 16 MiB; stopped')
        return data, r.headers.get('Link','')

def get_json(url): return json.loads(get(url)[0])
def tree(revision):
    url=f'{BASE}/api/datasets/{REPO}/tree/{revision}?recursive=true&expand=false'
    rows=[]; seen=set()
    while url:
        if url in seen: raise ValueError('Pagination loop')
        seen.add(url)
        data, link=get(url); page=json.loads(data)
        if not isinstance(page,list): raise ValueError('Unexpected tree schema')
        rows.extend(page)
        match=re.search(r'<([^>]+)>\s*;\s*rel="next"',link)
        url=urljoin(BASE,match.group(1)) if match else None
    return rows

def textval(row,*names):
    for k in names:
        v=row.get(k)
        if isinstance(v,str) and v.strip(): return v.strip()
    return ''

def norm(s): return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())
def titlekey(s):
    # Conservative grouping of obvious numbered versions; not a verified work ID.
    return norm(re.sub(r'\(\s*\d+\s*[-–]?\s*(нұсқа|нуска|версия|вариант|version)\s*\)', '', s, flags=re.I))

def match_path(row, files, by_name):
    vals=[]
    for k in ('file_name','path','file_path','filename','audio','audio_path','file'):
        v=row.get(k)
        if isinstance(v,dict): v=v.get('path')
        if isinstance(v,str) and v.strip(): vals.append(v.strip().replace('\\','/').removeprefix('./'))
    matches=set()
    for v in vals:
        for p in (v, 'data/'+v):
            if p in files: matches.add(p)
        if '/' not in v and len(by_name.get(v,[]))==1: matches.add(by_name[v][0])
    return next(iter(matches)) if len(matches)==1 else ''

def build(rows, tree_rows, revision):
    files={r['path']:r for r in tree_rows if r.get('type')=='file' and PurePosixPath(r['path']).suffix.lower() in AUDIO}
    by_name=defaultdict(list)
    for p in files: by_name[PurePosixPath(p).name].append(p)
    inventory=[]
    for i,r in enumerate(rows,1):
        if not isinstance(r,dict): raise ValueError('Non-object metadata row')
        path=match_path(r,files,by_name)
        title=textval(r,'title','name','track_title')
        category=textval(r,'type','category','genre').lower()
        parent=PurePosixPath(path).parts if path else ()
        folder_cat=next((x for x in parent[:-1] if x in GROUPS or x in EXCLUDED),'')
        if not category: category=folder_cat
        artist=textval(r,'performer','artist','artist_name','performer_name','musician')
        composer=textval(r,'composer','composer_name')
        try: duration=float(r.get('duration',r.get('duration_seconds','nan')))
        except (ValueError,TypeError): duration=float('nan')
        size=files.get(path,{}).get('size') if path else None
        if not isinstance(size,int) or size<1: size=None
        reasons=[]
        if category not in GROUPS: reasons.append('excluded_or_unknown_category')
        if folder_cat and category!=folder_cat: reasons.append('category_conflict')
        if not path: reasons.append('unresolved_audio_path')
        if not title: reasons.append('missing_title')
        if not math.isfinite(duration) or duration<30: reasons.append('missing_or_short_duration')
        if size is None: reasons.append('missing_size')
        source_id=digest((REPO+'@'+revision+'\0'+(path or f'row:{i}')).encode())[:20]
        key=titlekey(title)
        inventory.append(dict(source_id=source_id,metadata_row=i,source_path=path,title=title,source_category=category,folder_category=folder_cat,
          language=textval(r,'language','lang'),duration_s=duration if math.isfinite(duration) else '',source_bytes=size or '',
          artist_as_supplied=artist,composer_as_supplied=composer,composition_key_heuristic=key,source_revision=revision,source_license='CC BY-NC 4.0 (dataset-level; item review pending)',
          source_url=f'{BASE}/datasets/{REPO}/blob/{revision}/{quote(path,safe="/")}' if path else '',eligibility='eligible_for_review' if not reasons else ';'.join(reasons)))
    counts=Counter(r['source_path'] for r in inventory if r['source_path'])
    for r in inventory:
        if counts[r['source_path']]>1: r['eligibility']='duplicate_path_metadata_review'
    # Stable candidate queue; one heuristic composition key across all categories.
    # No substitution from excluded or underfilled strata.
    candidates=[]; used=set()
    for cat in GROUPS:
        pool=sorted((r for r in inventory if r['source_category']==cat and r['eligibility']=='eligible_for_review'),key=lambda r:digest((SEED+'\0'+r['source_id']).encode()))
        n=0
        for r in pool:
            if r['composition_key_heuristic'] in used: continue
            used.add(r['composition_key_heuristic']); n+=1
            candidates.append(dict(**r,review_rank=n,performer_verified='',composition_verified='',instrumentation='',vocal_status='',recording_era='',rights_review='',cross_dataset_duplicate_review='',approval='PENDING',notes=''))
            if n==CAP: break
    return inventory,candidates,files

def write_csv(path, rows, fields=None):
    fields=fields or list(rows[0]) if rows else fields or ['status']
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def main(output,revision='main'):
    output=Path(output).expanduser()
    if output.exists(): raise FileExistsError(f'Choose a new output directory; not overwriting {output}')
    info=get_json(f'{BASE}/api/datasets/{REPO}/revision/{quote(revision,safe="")}')
    sha=info.get('sha','')
    if not re.fullmatch('[a-f0-9]{40}',sha): raise ValueError('Could not pin exact dataset revision')
    meta,_=get(f'{BASE}/datasets/{REPO}/resolve/{sha}/metadata.jsonl')
    card,_=get(f'{BASE}/datasets/{REPO}/resolve/{sha}/README.md')
    rows=[json.loads(line) for line in meta.decode('utf-8-sig').splitlines() if line.strip()]
    tree_rows=tree(sha)
    inventory,candidates,files=build(rows,tree_rows,sha)
    if not inventory: raise ValueError('Empty metadata')
    output.mkdir(parents=True,exist_ok=False)
    (output/'source_metadata.jsonl').write_bytes(meta)
    (output/'source_README.md').write_bytes(card)
    (output/'source_tree.json').write_text(json.dumps(tree_rows,ensure_ascii=False,indent=2),encoding='utf-8')
    write_csv(output/'inventory.csv',inventory)
    candidate_fields=list(inventory[0])+['review_rank','performer_verified','composition_verified','instrumentation','vocal_status','recording_era','rights_review','cross_dataset_duplicate_review','approval','notes']
    write_csv(output/'candidate_review.csv',candidates,candidate_fields)
    counts=Counter(r['source_category'] for r in inventory)
    selected=Counter(r['source_category'] for r in candidates)
    report=dict(repo=REPO,revision=sha,requested_revision=revision,retrieved_at_utc=datetime.now(timezone.utc).isoformat(),metadata_sha256=digest(meta),card_sha256=digest(card),metadata_rows=len(rows),audio_paths_in_tree=len(files),source_category_counts=dict(counts),metadata_keys=sorted({k for r in rows for k in r}),source_artist_field_present=sum(bool(r['artist_as_supplied']) for r in inventory),eligibility_counts=dict(Counter(r['eligibility'] for r in inventory)),candidate_counts={g:selected[g] for g in GROUPS},candidate_source_bytes=sum(int(r['source_bytes']) for r in candidates),seed=SEED,cap_per_category=CAP,audio_downloaded=0,model_inference=False,status='candidate_review_only')
    (output/'inventory_receipt.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest={p.name:digest(p.read_bytes()) for p in output.iterdir() if p.is_file()}
    (output/'manifest.sha256.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print('Review candidate_review.csv before acquiring any audio.')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',required=True); p.add_argument('--revision',default='main'); a=p.parse_args(); main(a.output,a.revision)
