from pathlib import Path
import argparse
import pandas as pd
parser=argparse.ArgumentParser(description='Sensitivity checks for exploratory candidate rankings')
parser.add_argument('--output', type=Path, required=True)
R=parser.parse_args().output
c=pd.read_csv(R/'tables/candidate_ranking.csv')
g=pd.read_csv(R/'tables/genre_statistics_supported.csv')
for w in [.5,1,2]:
 c[f'listening_score_{w:g}s']=c.association_strength*(c.effective_artists/20)*(1-c[f'boundary_{w:g}s'])
 c[f'listening_rank_{w:g}s']=c[f'listening_score_{w:g}s'].rank(ascending=False,method='min')
c['association_only_rank']=c.association_strength.rank(ascending=False,method='min');c['track_dedup_listening_score']=c.association_strength*c.track_weighted_effective_artists/20*(1-c.boundary_1s)
c.to_csv(R/'tables/candidate_ranking_sensitivity.csv',index=False)
# Separate positive-association route avoids conflating depletion with enrichment.
gp=g[g.rd_ci_low>0].sort_values('conservative_abs_rd',ascending=False).drop_duplicates('feature_id')
e=c.drop(columns=['genre_top','risk_difference','conservative_abs_rd','q_bh_track_independence','association_strength']).merge(gp[['feature_id','genre_top','risk_difference','conservative_abs_rd']],on='feature_id')
e['enrichment_listening_score']=e.conservative_abs_rd*e.effective_artists/20*(1-e.boundary_1s)
e.sort_values('enrichment_listening_score',ascending=False).to_csv(R/'tables/enrichment_candidate_ranking.csv',index=False)
