import os, json, math
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley
from scipy.spatial import cKDTree, ConvexHull

AA3 = {
 'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I',
 'LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V',
 'MSE':'M','HID':'H','HIE':'H','HIP':'H','CYX':'C','CYM':'C','ASH':'D','GLH':'E','LYN':'K'
}
MAX_ASA = {'A':129.0,'R':274.0,'N':195.0,'D':193.0,'C':167.0,'Q':225.0,'E':223.0,'G':104.0,
           'H':224.0,'I':197.0,'L':201.0,'K':236.0,'M':224.0,'F':240.0,'P':159.0,'S':155.0,
           'T':172.0,'W':285.0,'Y':263.0,'V':174.0}
KD = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,'H':-3.2,'I':4.5,
      'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
CHARGE = {'D':-1.0,'E':-1.0,'K':1.0,'R':1.0,'H':0.1}
HYDRO = set('AVILMFWYC')
AROM = set('FWY')

def load_structure(path):
    parser = PDBParser(QUIET=True)
    st = parser.get_structure('x', path)
    return st

def residue_table(path, do_sasa=True):
    st = load_structure(path)
    if do_sasa:
        ShrakeRupley().compute(st, level='R')
    model = st[0]
    rows=[]
    for ch in model:
        # retain standard polymer residues in order
        residues=[r for r in ch.get_residues() if r.id[0]==' ' and r.resname in AA3]
        for idx,r in enumerate(residues):
            aa=AA3.get(r.resname,'X')
            ca = r['CA'].coord if 'CA' in r else np.mean([a.coord for a in r],axis=0)
            bf = float(np.mean([a.bfactor for a in r])) if len(r) else 0.0
            sasa = float(getattr(r,'sasa',np.nan))
            rows.append({
                'chain':ch.id, 'resnum':str(r.id[1]), 'icode':str(r.id[2]).strip(),
                'reskey':f'{ch.id}:{r.id[1]}{str(r.id[2]).strip()}',
                'resname':r.resname, 'aa':aa, 'seq_index':idx,
                'ca_x':float(ca[0]),'ca_y':float(ca[1]),'ca_z':float(ca[2]),
                'bfactor_mean':bf,'sasa':sasa,
                'rel_sasa': sasa/MAX_ASA.get(aa,200.0) if np.isfinite(sasa) else np.nan
            })
    df=pd.DataFrame(rows)
    return df

def _sphere_curvature(coords, rel_sasa, radius=10.0, min_neighbors=6):
    """Local surface curvature from a least-squares sphere fit to nearby exposed CA atoms.
    Positive = convex (outward-bulging), negative = concave/groove. Units A^-1, clipped to +/-0.5."""
    n=len(coords)
    out=np.full(n, np.nan)
    center=coords.mean(axis=0)
    surf = np.isfinite(rel_sasa) & (rel_sasa >= 0.20)
    if surf.sum()<8:
        surf = np.ones(n,dtype=bool)
    surf_idx=np.where(surf)[0]
    surf_coords=coords[surf_idx]
    surf_tree=cKDTree(surf_coords)
    for i in range(n):
        p=coords[i]
        nbr_idx = surf_tree.query_ball_point(p, r=radius)
        nbrs = surf_idx[nbr_idx]
        nbrs = nbrs[nbrs != i]
        if len(nbrs) < min_neighbors:
            nbr_idx = surf_tree.query_ball_point(p, r=radius*1.35)
            nbrs = surf_idx[nbr_idx]
            nbrs = nbrs[nbrs != i]
        if len(nbrs) < min_neighbors:
            continue
        pts=coords[nbrs]
        # fit sphere: 2*p.c + k = |p|^2, R^2 = k + |c|^2
        A=np.column_stack([2*pts, np.ones(len(pts))])
        b=(pts**2).sum(axis=1)
        try:
            sol,*_=np.linalg.lstsq(A,b,rcond=None)
            c=sol[:3]; k=sol[3]
            R2=k+float(c@c)
            if R2<=1e-6: continue
            R=np.sqrt(R2)
            outward=p-center
            if np.linalg.norm(outward)<1e-6: continue
            # If sphere center lies inward (opposite outward direction) -> convex patch
            sign = 1.0 if np.dot(c-p, outward) < 0 else -1.0
            out[i]=np.clip(sign*(1.0/R), -0.5, 0.5)
        except Exception:
            pass
    return out

def compute_features(path):
    df = residue_table(path, do_sasa=True)
    if df.empty:
        return df
    coords = df[['ca_x','ca_y','ca_z']].to_numpy()
    # neighbor density
    tree = cKDTree(coords)
    counts = tree.query_ball_point(coords, r=10.0, return_length=True) - 1
    df['ca_neighbors_10A'] = counts
    # convex hull depth
    try:
        hull = ConvexHull(coords)
        # equations: n.x + d <= 0 for inside
        # depth inside = min_facets -(n.x + d); points on/outside -> 0
        vals = coords @ hull.equations[:,:3].T + hull.equations[:,3]
        depth = -vals.max(axis=1)  # since all vals <=0; nearest facet has max value
        df['hull_depth'] = np.maximum(depth, 0.0)
    except Exception:
        df['hull_depth'] = np.nan
    # pLDDT / B-factor
    b = df['bfactor_mean'].to_numpy()
    df['plddt'] = np.where((b>0)&(b<=100), b, np.nan)
    # z-score within chain if nonzero
    df['bfactor_z'] = np.nan
    for ch,g in df.groupby('chain'):
        vals=g['bfactor_mean'].to_numpy()
        if vals.std()>1e-6:
            df.loc[g.index,'bfactor_z'] = (vals-vals.mean())/vals.std()
    # chemistry
    df['kd'] = df['aa'].map(KD)
    df['charge'] = df['aa'].map(CHARGE).fillna(0.0)
    df['hydrophobic'] = df['aa'].isin(HYDRO).astype(int)
    df['aromatic'] = df['aa'].isin(AROM).astype(int)
    df['exposed_25'] = (df['rel_sasa']>=0.25).astype(int)
    # local curvature
    df['curvature_mean'] = _sphere_curvature(coords, df['rel_sasa'].to_numpy())
    # glycosylation sequons
    df['sequon_N'] = 0
    sequon_sites=[]
    for ch,g in df.groupby('chain', sort=False):
        g=g.sort_values('seq_index')
        seq=''.join(g['aa'].tolist())
        for i in range(len(seq)-2):
            if seq[i]=='N' and seq[i+1]!='P' and seq[i+2] in ('S','T'):
                row=g.iloc[i]
                sequon_sites.append((row['reskey'], row['ca_x'],row['ca_y'],row['ca_z']))
                df.loc[row.name,'sequon_N']=1
    if sequon_sites:
        sc=np.array([[s[1],s[2],s[3]] for s in sequon_sites],dtype=float)
        stree=cKDTree(sc)
        d,_=stree.query(coords, k=1)
        df['dist_to_sequon_N']=d
    else:
        df['dist_to_sequon_N']=np.nan
    df['is_glyco_N'] = df['sequon_N'].astype(int)
    return df

def aggregate_surface(df):
    if df.empty: return {}
    s=df[df['exposed_25']==1]
    if len(s)==0: s=df
    return {
        'n_res':len(df), 'n_surface':len(s),
        'surface_frac': len(s)/len(df),
        'mean_kd_surface': s['kd'].mean(), 'mean_kd_all': df['kd'].mean(),
        'mean_hyd_frac_surface': s['hydrophobic'].mean(),
        'mean_arom_frac_surface': s['aromatic'].mean(),
        'mean_charge_density_surface': s['charge'].mean(),
        'mean_curvature_surface': s['curvature_mean'].mean(),
        'mean_hull_depth_surface': s['hull_depth'].mean(),
        'mean_ca_neighbors_surface': s['ca_neighbors_10A'].mean(),
        'mean_plddt_surface': s['plddt'].mean() if s['plddt'].notna().any() else np.nan,
        'sequon_count': int(df['sequon_N'].sum()),
        'sequon_per_100res': 100*df['sequon_N'].sum()/len(df),
    }
