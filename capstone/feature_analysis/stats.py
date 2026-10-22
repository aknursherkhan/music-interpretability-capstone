import heapq
import numpy as np

class Statistics:
    def __init__(self, features=4096, top_n=20):
        if top_n < 1: raise ValueError('top_n must be positive')
        self.features=features; self.top_n=top_n; self.vectors=0; self.tracks=0
        self.count=np.zeros(features,dtype=np.int64); self.total=np.zeros(features,dtype=np.float64)
        self.maximum=np.zeros(features); self.active_tracks=np.zeros(features,dtype=np.int64)
        self.heaps=[[] for _ in range(features)]; self.coverage=[]
        self.genre_tracks={}; self.genre_active={}; self.metadata={}; self.seen=set()
    def begin(self, meta):
        meta={**meta, 'track_id':str(meta['track_id'])}
        tid=meta['track_id']
        if tid in self.metadata: raise ValueError('Track repeated')
        self.metadata[tid]={k:v for k,v in meta.items() if k!='token_indices'}
        self.current=meta; self.seen=set()
    def update(self, indices, values, position):
        indices=np.asarray(indices); values=np.asarray(values)
        if indices.shape!=values.shape or indices.ndim!=2 or not np.isfinite(values).all() or (values<0).any():
            raise ValueError('Invalid sparse activation batch')
        if (indices<0).any() or (indices>=self.features).any(): raise ValueError('Invalid feature index')
        self.vectors+=len(values)
        rows,cols=np.nonzero(values>0); ids=indices[rows,cols]; vals=values[rows,cols].astype(np.float64)
        self.count+=np.bincount(ids,minlength=self.features)
        self.total+=np.bincount(ids,weights=vals,minlength=self.features)
        np.maximum.at(self.maximum,ids,vals)
        self.seen.update(ids.tolist())
        # Keep only batch top-N candidates per feature; O(batch*k), not corpus*features.
        order=np.argsort(ids,kind='stable'); sorted_ids=ids[order]
        starts=np.r_[0,np.flatnonzero(np.diff(sorted_ids))+1,len(order)]
        for lo,hi in zip(starts[:-1],starts[1:]):
            pick=order[lo:hi]
            if not len(pick): continue
            f=int(ids[pick[0]]); pos=rows[pick]+position
            rank=np.lexsort((pos,-vals[pick]))[:self.top_n]
            for j in rank:
                r=int(pos[j]); value=float(vals[pick[j]])
                # High value wins; equal values prefer smaller track ID, then position.
                item=(value,-int(self.current['track_id']),-r,self.current['track_id'])
                heap=self.heaps[f]
                if len(heap)<self.top_n: heapq.heappush(heap,item)
                elif item>heap[0]: heapq.heapreplace(heap,item)
    def end(self):
        ids=np.array(sorted(self.seen),dtype=int); self.active_tracks[ids]+=1
        g=self.current['genre_top']; self.genre_tracks[g]=self.genre_tracks.get(g,0)+1
        self.genre_active.setdefault(g,np.zeros(self.features,dtype=np.int64))[ids]+=1
        self.tracks+=1
        self.coverage.append(dict(tracks=self.tracks,track_id=self.current['track_id'],
                                  features_observed=int((self.count>0).sum()),
                                  fraction_observed=float((self.count>0).mean())))
    def summaries(self):
        for f in range(self.features):
            yield dict(feature_id=f,activation_count=int(self.count[f]),
                       activation_fraction=float(self.count[f]/self.vectors),
                       active_tracks=int(self.active_tracks[f]),
                       mean_positive_activation=float(self.total[f]/self.count[f]) if self.count[f] else None,
                       max_positive_activation=float(self.maximum[f]) if self.count[f] else None)
    def examples(self):
        for f,heap in enumerate(self.heaps):
            for rank,(v,neg_tid,neg_pos,tid) in enumerate(sorted(heap,reverse=True),1):
                pos=-neg_pos
                yield dict(feature_id=f,rank=rank,track_id=tid,position=pos,
                           decoder_token_index=pos+4,timestamp_seconds=(pos+3)/50,
                           earliest_codebook_frame_seconds=pos/50,activation=v,
                           **{k:self.metadata[tid][k] for k in ('genre_top','artist_id','group')})
    def genres(self):
        for genre,n in sorted(self.genre_tracks.items()):
            for f in range(self.features):
                active=int(self.genre_active[genre][f]); total=int(self.active_tracks[f])
                share=active/total if total else None
                yield dict(feature_id=f,genre_top=genre,genre_tracks=n,active_tracks_in_genre=active,
                           p_active_given_genre=active/n,p_genre_given_active=share,
                           genre_base_rate=n/self.tracks,
                           lift=share/(n/self.tracks) if share is not None else None)
