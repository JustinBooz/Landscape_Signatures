"""Exploratory absolute yaw from a level equirectangular image and LV95 LiDAR.

Clockwise world azimuth is measured from north. Image azimuth is measured
clockwise from the centre column. A positive image shift implies a negative
world heading of that centre column. No recorded heading enters the fit.
This estimator does not solve camera tilt, horizontal position or visibility
for scene-graph nodes. Its support labels are operational heuristics.
"""
import numpy as np
import cv2
from scipy.ndimage import maximum_filter1d, distance_transform_edt

DEFAULTS = dict(width=1440, radius_m=150., min_distance_m=4.,
                eye_heights_m=[1.5, 2., 2.5, 3., 3.5], edge_clip_px=6.,
                min_columns=120, min_sectors=6, max_sector_disagreement_deg=3.,
                min_improvement=0.35, min_distinct_peak_margin=0.12,
                max_near_best_height_yaw_spread_deg=5.)


def circular_error(a, b):
    return float(abs((a-b+180.) % 360.-180.))


def score_curve(edt, cols, rows, clip=6.):
    """All yaw hypotheses, O(width * supported columns), bounded workspace."""
    w=edt.shape[1]
    if not len(cols):
        return np.full(w, np.nan)
    return np.array([np.minimum(edt[rows[cols], (cols+s) % w], clip).mean()
                     for s in range(w)])


def fit(rgb, xyz, classification, e, n, config=None):
    cfg={**DEFAULTS, **(config or {})}
    w=int(cfg['width']); h=w//2
    if rgb.ndim != 3 or abs(rgb.shape[1]/rgb.shape[0]-2.) > .02:
        return dict(status='image_invalid', reason='Expected full 2:1 equirectangular panorama'), None
    im=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    edt=distance_transform_edt(cv2.Canny(gray,70,150)==0)
    dx=xyz[:,0]-e; dy=xyz[:,1]-n; distance=np.hypot(dx,dy)
    valid=np.isfinite(xyz).all(1)
    ground=xyz[valid & (classification==2) & (distance<5),2]
    ground_radius=5
    if len(ground)<20:
        ground=xyz[valid & (classification==2) & (distance<15),2]; ground_radius=15
    if len(ground)<20:
        return dict(status='missing_ground', reason='Fewer than20 classified ground points within15m'), None
    z=float(np.median(ground))
    near=valid & (distance>cfg['min_distance_m']) & (distance<cfg['radius_m'])
    # Swiss LAS building classes plus low/medium/high vegetation for occlusion.
    # Unknown classes can obstruct a roofline, but cannot supply one themselves.
    support=near & np.isin(classification,[1,2,3,4,5,6,26,27])
    buildings=near & np.isin(classification,[6,26,27])
    az=np.arctan2(dx,dy)
    xx=np.floor((az/(2*np.pi)+.5)*w).astype(int) % w
    candidates=[]; models={}
    for height in cfg['eye_heights_m']:
        elev=np.arctan2(xyz[:,2]-z-height,distance)
        top=np.full(w,-np.inf); roof=np.full(w,-np.inf)
        np.maximum.at(top,xx[support],elev[support])
        np.maximum.at(roof,xx[buildings],elev[buildings])
        top=maximum_filter1d(top,size=5,mode='wrap')
        roof=maximum_filter1d(roof,size=5,mode='wrap')
        finite=np.isfinite(top)&np.isfinite(roof)
        delta=np.full(w,np.inf); delta[finite]=abs(top[finite]-roof[finite])
        use=finite&(delta<np.deg2rad(.5))&(roof>np.deg2rad(1))&(roof<np.deg2rad(35))
        cols=np.flatnonzero(use)
        rows=np.clip(np.rint((.5-np.where(finite,roof,0)/np.pi)*h),0,h-1).astype(int)
        sector=(cols*36//w); tr=cols[sector%2==0]; te=cols[sector%2==1]
        if len(tr)<30 or len(te)<30: continue
        curve=score_curve(edt,tr,rows,cfg['edge_clip_px'])
        test=score_curve(edt,te,rows,cfg['edge_clip_px'])
        best=int(np.argmin(curve)); other=np.arange(w)
        dist=np.minimum(abs(other-best),w-abs(other-best))*360/w
        second=int(np.argmin(np.where(dist>10,curve,np.inf)))
        med=float(np.median(curve)); b=float(curve[best])
        rec=dict(eye_height_m=float(height),ground_z_m=z,ground_radius_m=ground_radius,
                 ground_points=len(ground),roofline_columns=len(cols),
                 occupied_10deg_sectors=len(np.unique(sector)),
                 fit_columns=len(tr),check_columns=len(te),
                 image_shift_deg=float(best*360/w),centre_heading_deg=float((-best*360/w)%360),
                 fit_edge_distance_px=b,check_edge_distance_px=float(test[best]),
                 check_best_heading_deg=float((-int(np.argmin(test))*360/w)%360),
                 sector_disagreement_deg=circular_error(best*360/w,int(np.argmin(test))*360/w),
                 median_yaw_edge_distance_px=med,
                 improvement_over_median=float((med-b)/max(med,1e-9)),
                 distinct_peak_margin=float((curve[second]-b)/max(curve[second],1e-9)),
                 alternative_heading_deg=float((-second*360/w)%360))
        candidates.append(rec);models[float(height)]=(cols,rows,curve,test,xx,distance)
    if not candidates:
        return dict(status='insufficient_roofline',reason='Insufficient visible building roofline in both azimuth partitions',
                    ground_z_m=z,building_points=int(buildings.sum())),None
    best=min(candidates,key=lambda r:r['fit_edge_distance_px'])
    near_best=[c for c in candidates if c['fit_edge_distance_px']<=best['fit_edge_distance_px']*1.15+1e-9]
    height_spread=max(circular_error(c['centre_heading_deg'],best['centre_heading_deg']) for c in near_best)
    best['near_best_height_yaw_spread_deg']=height_spread
    reasons=[]
    if best['roofline_columns']<cfg['min_columns']: reasons.append('sparse_roofline')
    if best['occupied_10deg_sectors']<cfg['min_sectors']: reasons.append('narrow_angular_support')
    if best['sector_disagreement_deg']>cfg['max_sector_disagreement_deg']: reasons.append('sectors_disagree')
    if best['improvement_over_median']<cfg['min_improvement']: reasons.append('weak_yaw_contrast')
    if best['distinct_peak_margin']<cfg['min_distinct_peak_margin']: reasons.append('competing_yaw_peak')
    if height_spread>cfg['max_near_best_height_yaw_spread_deg']: reasons.append('height_yaw_ambiguity')
    best.update(status='candidate_supported' if not reasons else 'ambiguous',reasons=reasons,
                pose_scope='yaw and height only; assumes level panorama and fixed recorded XY',
                orientation_accuracy='unvalidated; sector disagreement is not a calibrated uncertainty interval',
                height_candidates=candidates.copy())
    # Avoid retaining bestrec recursively in its own candidate list.
    best['height_candidates']=[{k:v for k,v in c.items() if k!='height_candidates'} for c in candidates]
    return best,dict(image=im,cols=models[best['eye_height_m']][0],rows=models[best['eye_height_m']][1],
                     fit_curve=models[best['eye_height_m']][2],check_curve=models[best['eye_height_m']][3])


def overlay(diagnostic,result):
    """Two rows: original panorama with projected roofline; north-centred image."""
    im=diagnostic['image'].copy(); h,w=im.shape[:2]
    shift=int(round(result['image_shift_deg']*w/360))
    for c in diagnostic['cols']:
        cv2.circle(im,((int(c)+shift)%w,int(diagnostic['rows'][c])),1,(255,35,35),-1)
    north=np.roll(diagnostic['image'],-shift,axis=1)
    canvas=np.full((2*h+70,w,3),255,np.uint8)
    canvas[30:30+h]=im;canvas[h+65:h+65+h]=north
    cv2.putText(canvas,'Source image with projected LiDAR roofline',(10,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),1)
    cv2.putText(canvas,'Reoriented to north at centre; yaw only, parallax and tilt unresolved',(10,h+55),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),1)
    return canvas
