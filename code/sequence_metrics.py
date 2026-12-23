import numpy as np, re, math

# ---------- basic scales ----------
KD = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,'H':-3.2,'I':4.5,
      'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
A3V = {'I':1.9136,'F':1.8456,'V':1.6856,'L':1.4716,'Y':1.2506,'W':1.1286,'M':1.0016,'C':0.6956,
       'A':0.0556,'T':-0.0674,'S':-0.2024,'P':-0.2424,'G':-0.4434,'H':-0.9414,'Q':-1.1394,
       'N':-1.2104,'K':-1.6164,'D':-1.7014,'E':-1.7304,'R':-1.7534}
HYDRO = set('AVILMFWYC')
AROM = set('FWY')
CHARGE_PH74 = {'D':-1.0,'E':-1.0,'K':1.0,'R':1.0,'H':0.1}
# CamSol-like parameters
CS = {'A':[0,-0.39,0.79,0.7],'C':[0,2.25,0.49,0.84],'D':[-1,3.81,0.65,0.68],'E':[-1,2.91,0.97,0.73],
      'F':[0,-2.27,0.77,0.98],'G':[0,0.05,0.21,0.15],'H':[0,0.64,0.8,0.8],'I':[0,-1.82,0.93,1.0],
      'K':[1,2.77,0.88,0.73],'L':[0,-1.82,0.98,0.86],'M':[0,-0.96,0.82,0.82],'N':[0,1.91,0.61,0.6],
      'P':[0,-0.99,0.17,0.09],'Q':[0,1.3,0.78,0.77],'R':[1,3.5,0.95,0.79],'S':[0,1.24,0.67,0.67],
      'T':[0,1.0,0.52,0.86],'V':[0,-1.3,0.75,1.05],'W':[0,-2.13,0.64,0.86],'Y':[0,-1.47,0.73,0.89]}
CS_COEF = np.array([0.598,0.318,5.77,-4.807])
AA_POLAR = {'A':0,'C':0,'D':1,'E':1,'F':2,'G':0,'H':1,'I':2,'K':1,'L':2,'M':2,'N':1,'P':0,'Q':1,'R':1,'S':0,'T':0,'V':2,'W':0,'Y':0}

def _charge_gate(charges):
    n=len(charges); out=np.zeros(n)
    for i in range(n):
        lo=max(0,i-5); hi=min(n,i+6)
        js=np.arange(lo,hi)
        w=np.exp(-((js-i)**4)/200.0)
        out[i]=np.sum(charges[lo:hi]*w)
    return out

def camsol_score(seq):
    if len(seq)<3: return np.nan
    params=np.array([CS.get(a,[0,0,0,0]) for a in seq],dtype=float).T  # 4 x L
    # charge, hydropathy, alpha, beta
    si = np.dot(CS_COEF, params)
    n=len(seq)
    # smoothing over 7-residue window
    si_s=np.zeros(n)
    for i in range(n):
        lo=max(0,i-3); hi=min(n,i+4)
        si_s[i]=np.mean(si[lo:hi])
    # hydrophobic/hydrophilic pattern term
    types=np.array([AA_POLAR.get(a,0) for a in seq])
    pat=np.zeros(n)
    for i in range(2,n-2):
        if types[i-2:i+3].sum() in (7,8):
            pat1=types[i-2]+types[i]+types[i+2]
            pat2=types[i-1]+types[i+1]
            if (pat1==3 and pat2==4) or (pat1==6 and pat2==2):
                pat[i]=1
    charges=np.array([CS.get(a,[0,0,0,0])[0] for a in seq],dtype=float)
    # gatekeeper effect (relative window)
    gate=_charge_gate(charges)
    prof=si_s + (-2.816)*pat + 0.152*gate
    # overall score = mean over residues with |profile|>0
    m=prof[np.abs(prof)>0]
    return float(np.mean(m)) if len(m) else np.nan

def seq_features(seq):
    seq=seq.strip().upper()
    L=len(seq)
    if L==0: return {}
    counts={a:seq.count(a) for a in 'ACDEFGHIKLMNPQRSTVWY'}
    # motifs
    n_glyco=len(re.findall(r'N[^P][ST]',seq))
    # O-glyc rich windows: S/T >=3 in 6
    o_glyco=0
    for i in range(max(0,L-5)):
        if seq[i:i+6].count('S')+seq[i:i+6].count('T')>=3:
            o_glyco+=1
    deamid=len(re.findall(r'NG|NS|NT',seq))
    iso=len(re.findall(r'DG|DS|DT',seq))
    oxid=seq.count('M')+seq.count('W')
    trypsin=len(re.findall(r'[KR](?=[^P])',seq))
    chymo=len(re.findall(r'[FYWL](?=[^P])',seq))
    cys=seq.count('C')
    # charge/pI
    net_charge=sum(CHARGE_PH74.get(a,0) for a in seq)
    pos=(seq.count('K')+seq.count('R')+0.1*seq.count('H'))/L
    neg=(seq.count('D')+seq.count('E'))/L
    gravy=float(np.mean([KD.get(a,0) for a in seq]))
    # aggrescan
    vals=np.array([A3V.get(a,0.0) for a in seq])
    ag_mean=float(vals.mean())
    windows=[vals[i:i+5] for i in range(max(0,L-4))]
    ag_max5=float(max([w.mean() for w in windows])) if windows else np.nan
    hot=[]
    for i in range(max(0,L-4)):
        w=seq[i:i+5]
        if len(w)==5 and ('P' not in w) and vals[i:i+5].mean()>-0.02:
            hot.append(i)
    hot_count=len(hot)
    # residues in hotspot windows
    hot_res=set()
    for i in hot:
        for j in range(i,i+5): hot_res.add(j)
    # net charge at pH 7.4 with simple pKa-based fraction (for pI-like behavior)
    # use BioPython formula for pI
    try:
        from Bio.SeqUtils.IsoelectricPoint import IsoelectricPoint
        pI=IsoelectricPoint(seq).pi()
    except Exception:
        pI=np.nan
    # simple hydrophobic window
    hyd_vals=np.array([1.0 if a in HYDRO else 0.0 for a in seq])
    hyd_max7=float(max([hyd_vals[i:i+7].mean() for i in range(max(0,L-6))])) if L>=7 else float(hyd_vals.mean())
    # aromatic / positive patches
    feats={
        'length':L,
        'camsol':camsol_score(seq),
        'aggrescan_mean':ag_mean,
        'aggrescan_max5':ag_max5,
        'aggrescan_hotspot_count':hot_count,
        'aggrescan_hotspot_frac':hot_count/max(1,L-4),
        'aggrescan_hotspot_res_frac':len(hot_res)/L,
        'gravy':gravy,
        'net_charge':net_charge,
        'charge_density':net_charge/L,
        'positive_frac':pos,
        'negative_frac':neg,
        'aromatic_frac':sum(counts[a] for a in AROM)/L,
        'hydrophobic_frac':sum(counts[a] for a in HYDRO)/L,
        'cys_count':cys,
        'n_glyco_sequon':n_glyco,
        'o_glyco_rich_windows':o_glyco,
        'deamidation_motifs':deamid,
        'isomerization_motifs':iso,
        'oxidation_residues':oxid,
        'trypsin_sites':trypsin,
        'chymotrypsin_sites':chymo,
        'trypsin_per100':100*trypsin/L,
        'chymotrypsin_per100':100*chymo/L,
        'hydrophobic_window_max7':hyd_max7,
        'pI':pI,
        'molecular_weight':float(sum({'A':89.09,'R':174.20,'N':132.12,'D':133.10,'C':121.16,'Q':146.15,'E':147.13,'G':75.07,'H':155.16,'I':131.17,'L':131.17,'K':146.19,'M':149.21,'F':165.19,'P':115.13,'S':105.09,'T':119.12,'W':204.23,'Y':181.19,'V':117.15}.get(a,0) for a in seq)-18.015 * max(len(seq) - 1, 0)),
    }
    for a in 'ACDEFGHIKLMNPQRSTVWY':
        feats[f'aa_{a}_frac']=counts[a]/L
    return feats
