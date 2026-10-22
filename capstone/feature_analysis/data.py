"""Official validation metadata and one verified memory-mapped shard at a time."""
import json
import tempfile
from pathlib import Path
import numpy as np
from .common import Reader, sha
from .vendor.capstone_io.activation_loader import ActivationLoader

class Validation:
    def __init__(self, audit, auth='cli', cache=None, local_blobs=None):
        self.audit=Path(audit); self.cache=cache; self.local_blobs=Path(local_blobs) if local_blobs else None
        self.loader=ActivationLoader(audit,split='validation')
        if self.loader.run_id != '701b7fd280b321aefa307f7d5043b00e0f78688512c51602e0923214ffdea79b':
            raise ValueError('Not the frozen audited activation corpus')
        self.reader=Reader('fma-activations-v1',auth) if not local_blobs else None
        files=[self.audit/'run.json',self.audit/'state.json']
        files += [self.audit/g['group']/name for g in self.loader.groups
                  for name in ('committed.json','uploads.json')]
        self.metadata_sha256={str(f.relative_to(self.audit)):sha(f) for f in files}
        self.receipts=[]
        n=sum(len(g['tracks']) for g in self.loader.groups)
        if n != 2504: raise ValueError('Expected 2504 retained official validation tracks')
    def tracks(self, limit=None):
        seen=set()
        for s in self.loader.shards(6):
            if limit is not None and len(seen)>=limit: return
            path=self.audit/s.group/'committed.json'
            if sha(path)!=self.metadata_sha256[str(path.relative_to(self.audit))]:
                raise ValueError('Metadata changed during analysis')
            commit=json.loads(path.read_text())
            meta={t['track_id']:t for t in commit['tracks']}
            with tempfile.TemporaryDirectory(prefix='validation-',dir=self.cache) as tmp:
                receipt=s.metadata['receipt']
                if receipt['bytes'] > 128*1024**2: raise ValueError('Shard exceeds cache bound')
                path=(self.local_blobs/s.metadata['blob']) if self.local_blobs else Path(tmp)/'shard.npy'
                if not self.local_blobs: self.reader.download(s.metadata['blob'],path,receipt['etag'])
                if path.stat().st_size != receipt['bytes'] or sha(path)!=receipt['sha256']:
                    raise ValueError('Activation checksum/size mismatch')
                a=np.load(path,mmap_mode='r',allow_pickle=False)
                try:
                    if list(a.shape)!=s.metadata['shape'] or a.dtype!=np.float32 or a.offset+a.nbytes!=receipt['bytes']:
                        raise ValueError('Activation layout mismatch')
                    self.receipts.append(dict(blob=s.metadata['blob'],**receipt))
                    for t in s.metadata['tracks']:
                        if limit is not None and len(seen)>=limit: return
                        tid=t['track_id']; m=meta[tid]
                        if tid in seen or m['official_split']!='validation': raise ValueError('Duplicate/wrong split')
                        indices=m['extraction']['retained_token_indices']
                        if indices!=list(range(4,1501)) or t['count']!=1497:
                            raise ValueError('Unexpected delayed token mapping')
                        seen.add(tid)
                        yield dict(track_id=tid,genre_top=m.get('genre_top') or 'Unknown',
                                   artist_id=m['artist_id'],group=s.group,token_indices=indices), a[t['offset']:t['offset']+t['count']]
                finally: a._mmap.close()
