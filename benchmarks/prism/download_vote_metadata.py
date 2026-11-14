"""Download only model names and timestamps from a pinned public dataset.

Requires pyarrow, fsspec and aiohttp; never retrieves conversation columns.
"""
import fsspec,pyarrow.parquet as pq,json,urllib.request,gzip,hashlib
from pathlib import Path
repo='lmarena-ai/arena-human-preference-140k';revision='6322995ab34d7c2693e3f47dd13fa5caa0789a74'
import argparse
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
out=p.parse_args().out;out.mkdir(parents=True,exist_ok=False)
all_rows=[];sources=[]
for i in range(7):
 name=f'data/train-{i:05d}-of-00007.parquet'
 url=f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}'
 with fsspec.open(url,'rb',block_size=1024*1024) as f:
  table=pq.read_table(f,columns=['model_a','model_b','timestamp'])
 rows=table.to_pylist()
 for r in rows:r['timestamp']=r['timestamp'].isoformat()
 all_rows.extend(rows);sources.append({'file':name,'rows':len(rows)})
 print(name,len(rows),flush=True)
p=out/'votes.jsonl.gz'
with gzip.open(p,'wt') as f:
 for row in all_rows:f.write(json.dumps(row)+'\n')
meta={'repo':repo,'revision':revision,'source_url':f'https://huggingface.co/datasets/{repo}',
      'license':'cc-by-4.0','columns':['model_a','model_b','timestamp'],'sources':sources,
      'rows':len(all_rows),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
      'scope':'Public vote timestamps; not request-arrival times or an unfiltered service trace',
      'original_prism_trace':False}
(out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
