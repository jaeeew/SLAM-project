#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# compute_ate_on_laserscan_timeline_final.py
#
# Purpose
# - Compute frame-wise ATE on LaserScan timestamps WITHOUT Umeyama/global alignment.
# - GT/EST trajectories from TF chain are interpolated to LaserScan timestamps.
# - Trim front/back equally; output time 't' is RELATIVE (seconds from first used scan).
#
# Notes
# - This is the raw absolute position error (includes global offset/drift).
# - A common relative time origin is used for interpolation to avoid epoch/relative mismatches.
#
# Example:
#   python compute_ate_on_laserscan_timeline_final.py \

#     --root ./data \

#     --out ./outputs/framewise_ate_scan_final.csv \

#     --scan_topic "/scan" \

#     --map "map|world" --odom "odom" --foot "base_footprint" --base "base_link" \

#     --tolerance 0.3 --trim 5.0
#
import argparse, glob, re
from pathlib import Path
import numpy as np, pandas as pd
from rosbags.highlevel import AnyReader

def q_to_R(qx,qy,qz,qw):
    x,y,z,w=qx,qy,qz,qw
    xx,yy,zz=x*x,y*y,z*z
    xy,xz,yz=x*y,x*z,y*z
    wx,wy,wz=w*x,w*y,w*z
    return np.array([
        [1-2*(yy+zz), 2*(xy-wz),   2*(xz+wy)],
        [2*(xy+wz),   1-2*(xx+zz), 2*(yz-wx)],
        [2*(xz-wy),   2*(yz+wx),   1-2*(xx+yy)],
    ],dtype=float)

def tf_to_mat(ts):
    tr = ts.transform.translation; q = ts.transform.rotation
    R = q_to_R(q.x,q.y,q.z,q.w)
    T = np.eye(4); T[:3,:3]=R; T[:3,3]=[tr.x,tr.y,tr.z]
    return T

def extract_tf_series(reader,parent_re,child_re,topics=('/tf','/tf_static')):
    prep,creg=re.compile(parent_re),re.compile(child_re)
    times=[]; mats=[]
    for topic in topics:
        conns=[c for c in reader.connections if c.topic==topic]
        if not conns: continue
        conn=conns[0]
        for _,stamp,raw in reader.messages(connections=[conn]):
            msg=reader.deserialize(raw,conn.msgtype)
            for ts in getattr(msg,'transforms',[]):
                parent=getattr(ts.header,'frame_id','')
                child=getattr(ts,'child_frame_id','')
                if prep.search(parent) and creg.search(child):
                    times.append(stamp/1e9); mats.append(tf_to_mat(ts))
    if not times: return np.empty((0,)),np.empty((0,4,4))
    idx=np.argsort(times)
    return np.asarray(times)[idx], np.asarray(mats)[idx]

def extract_scan_times(reader,scan_topic='/scan'):
    conns=[c for c in reader.connections if c.topic==scan_topic]
    if not conns: return np.empty((0,))
    conn=conns[0]; times=[]
    for _,stamp,_ in reader.messages(connections=[conn]):
        times.append(stamp/1e9)
    return np.asarray(times)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--scan_topic", default="/scan")
    ap.add_argument("--map", default="map|world")
    ap.add_argument("--odom", default="odom")
    ap.add_argument("--foot", default="base_footprint")
    ap.add_argument("--base", default="base_link")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tolerance", type=float, default=0.2)
    ap.add_argument("--trim", type=float, default=4.0)
    args=ap.parse_args()

    rows=[]
    bag_dirs=[Path(p).parent for p in glob.glob(f"{args.root}/**/rosbag_0.db3",recursive=True)]
    if not bag_dirs:
        print("[!] No rosbag_0.db3 under",args.root); return

    for b in sorted(bag_dirs):
        try:
            with AnyReader([b]) as r:
                t_mo,T_mo=extract_tf_series(r,args.map,args.odom)
                t_obf,T_obf=extract_tf_series(r,args.odom,args.foot)
                t_bfbl,T_bfbl=extract_tf_series(r,args.foot,args.base)
                scan_t=extract_scan_times(r,args.scan_topic)

            if t_mo.size==0 or t_obf.size==0 or scan_t.size==0:
                print(f"[!] Skip {b.name}: missing tf or scan"); continue

            T_bfbl_const=T_bfbl[0] if T_bfbl.shape[0]>0 else np.eye(4)

            # Build GT and EST positions at t_obf (tolerance to map->odom)
            G_all,E_all,t_all=[],[],[]
            for i,t in enumerate(t_obf):
                j=np.searchsorted(t_mo,t)
                cand=[];
                if j<len(t_mo): cand.append(j)
                if j-1>=0: cand.append(j-1)
                if not cand: continue
                k=min(cand,key=lambda a:abs(t_mo[a]-t))
                if abs(t_mo[k]-t)>args.tolerance: continue
                T_gt=T_mo[k]@T_obf[i]@T_bfbl_const
                T_es=T_obf[i]@T_bfbl_const
                G_all.append(T_gt[:3,3]); E_all.append(T_es[:3,3]); t_all.append(t)

            if not G_all: 
                print(f"[!] {b.name}: no synced GT/EST"); 
                continue

            G=np.asarray(G_all); E=np.asarray(E_all); t_all=np.asarray(t_all)

            # Trim by time using odom support and restrict scan frames
            tmin,tmax=t_all.min()+args.trim, t_all.max()-args.trim
            scan_mask=(scan_t>=tmin)&(scan_t<=tmax)
            scan_times_raw=scan_t[scan_mask]
            if scan_times_raw.size<2: 
                print(f"[!] {b.name}: no scan after trim"); 
                continue

            # Use a COMMON RELATIVE time axis to avoid mixing epoch/relative scales
            t0 = max(t_all.min(), scan_times_raw.min())
            t_all_rel = t_all - t0
            scan_times = scan_times_raw - t0

            # Interpolate G,E to scan_times (per-axis), no alignment
            def interp_col(arr): 
                return np.interp(scan_times, t_all_rel, arr)

            G_interp=np.column_stack([
                interp_col(G[:,0]),
                interp_col(G[:,1]),
                interp_col(G[:,2])
            ])
            E_interp=np.column_stack([
                interp_col(E[:,0]),
                interp_col(E[:,1]),
                interp_col(E[:,2])
            ])

            # Raw absolute position error per scan frame (NO Umeyama/global alignment)
            errors=np.linalg.norm(E_interp-G_interp,axis=1)
            ate_rms=float(np.sqrt(np.mean(errors**2)))
            print(f"[+] {b.name}: raw ATE_RMSE={ate_rms:.4f} (no-align), n={len(errors)}")

            for tt,ee in zip(scan_times,errors):
                rows.append(dict(bag_path=str(b),t=float(tt),error=float(ee)))

        except Exception as e:
            print(f"[!] {b.name} failed: {e}")

    if rows:
        out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(rows).to_csv(out,index=False)
        print(f"[✓] Saved {out} ({len(rows)} rows)")
    else:
        print("[!] No ATE computed (no-align)")

if __name__=="__main__":
    main()
