"""Prototype: correct rectilinear reprojection of stored Apple Look-Around faces.
CPU-only, sample-level. Produces before/after montage for visual validation."""
import os, io, math, json, tarfile, glob
os.environ.setdefault("OMP_NUM_THREADS","4")
import numpy as np
from PIL import Image
from equilib import Equi2Pers
from streetlevel import lookaround

OUT="graph_pipeline/outputs/crop_audit"
EQUI_W, EQUI_H = 4096, 2048          # intermediate equirect canvas
OUT_SIZE = 518
FOV_X_DEG = 68.0                     # rectilinear output FOV (was an over-wide 90 square)

# suffix -> the two face indices stored as img1,img2
SUF_FACES = {"face0_face2":(0,2), "face1_face3":(1,3)}

def paste_face_to_equi(face_img, cm, equi):
    """Paste one Apple side face CENTERED in the equirect canvas. The face's world yaw is
    irrelevant for undistorting it, and centering (render yaw=0) keeps the pitch aim consistent
    across all faces (rendering at the true back-facing yaw flips the effective pitch sign)."""
    lp = cm.lens_projection
    phi_start = math.pi - (lp.fov_s/2)                 # center horizontally at phi=pi
    theta_start = (math.pi/2) - (lp.fov_h/2) - lp.cy
    fw = lp.fov_s * (EQUI_H/math.pi); fh = lp.fov_h * (EQUI_H/math.pi)
    x = phi_start*(EQUI_H/math.pi); y = theta_start*(EQUI_H/math.pi)
    scaled = face_img.resize((math.ceil(fw), math.ceil(fh)))
    equi.paste(scaled, (math.ceil(x), math.ceil(y)))
    return 0.0  # render head-on

def rectilinear_from_face(face_img, cm, pano):
    equi = Image.new("RGB",(EQUI_W,EQUI_H),(0,0,0))
    yaw_off = paste_face_to_equi(face_img, cm, equi)
    equi_arr = np.transpose(np.array(equi),(2,0,1))
    lp = cm.lens_projection
    # Render head-on at horizon (pitch=0): the face covers (fov_h/2 - cy) below the horizon,
    # so size the square FOV from that below-horizon room (x0.95 margin for rectilinear corner
    # stretch) -> no black. Also bound by horizontal coverage. Cap to a sane street-level FOV.
    below_room = math.degrees(lp.fov_h/2 - lp.cy)      # deg of coverage below horizon
    fov = min(2*below_room*0.95, math.degrees(lp.fov_s)*0.95, 72.0)
    e2p = Equi2Pers(height=OUT_SIZE, width=OUT_SIZE, fov_x=fov)
    pers = e2p(equi_arr, rots={'roll': 0.0, 'pitch': 0.0, 'yaw': yaw_off})
    return Image.fromarray(np.transpose(pers,(1,2,0)).astype('uint8'))

def model_view(face_img):
    """What the extractor currently feeds the model: resize shortest->518 + centercrop."""
    w,h=face_img.size; s=OUT_SIZE/min(w,h)
    r=face_img.resize((round(w*s),round(h*s)))
    l=(r.width-OUT_SIZE)//2; t=(r.height-OUT_SIZE)//2
    return r.crop((l,t,l+OUT_SIZE,t+OUT_SIZE))

def load_apple_samples(n=4):
    out=[]
    for t in sorted(glob.glob('/media/jubooz/Data_1/dataset-apple-recovery-*.tar')):
        with tarfile.open(t) as tf:
            members={m.name:m for m in tf if m.isfile()}
            stems=sorted({nm.rsplit('.',2)[0] for nm in members if nm.endswith('.meta.json')})
            for stem in stems:
                try:
                    meta=json.load(tf.extractfile(members[stem+'.meta.json']))
                    img1=Image.open(io.BytesIO(tf.extractfile(members[stem+'.img1.jpg']).read())).convert('RGB')
                    img2=Image.open(io.BytesIO(tf.extractfile(members[stem+'.img2.jpg']).read())).convert('RGB')
                    out.append((meta,img1,img2))
                except Exception: continue
                if len(out)>=n: return out
        if len(out)>=n: break
    return out

def main():
    samples=load_apple_samples(6)
    rows=[]
    for meta,img1,img2 in samples:
        pid=int(meta['pano_id'])
        try:
            tile=lookaround.get_coverage_tile_by_latlon(meta['lat'],meta['lon'])
            match=[p for p in tile.panos if p.id==pid]
            if not match:
                print(f"skip {pid}: no metadata match"); continue
            pano=match[0]
        except Exception as e:
            print(f"skip {pid}: {e}"); continue
        f_a,f_b=SUF_FACES[meta['suffix']]
        cma=pano.camera_metadata[f_a]; cmb=pano.camera_metadata[f_b]
        before_a=model_view(img1); before_b=model_view(img2)
        after_a=rectilinear_from_face(img1,cma,pano); after_b=rectilinear_from_face(img2,cmb,pano)
        rows.append((meta['suffix'],before_a,after_a,before_b,after_b))
        print(f"ok {pid} {meta['suffix']}")
    if not rows: print("no rows"); return
    # montage: each pano = 2 rows (faceA before|after, faceB before|after) ; label columns
    cell=OUT_SIZE
    M=Image.new("RGB",(cell*2, cell*len(rows)*2),(15,15,15))
    y=0
    for suf,ba,aa,bb,ab in rows:
        M.paste(ba,(0,y)); M.paste(aa,(cell,y)); y+=cell
        M.paste(bb,(0,y)); M.paste(ab,(cell,y)); y+=cell
    M.save(f"{OUT}/apple_before_after.jpg",quality=90)
    print("wrote",f"{OUT}/apple_before_after.jpg  (left=BEFORE model-view, right=AFTER rectilinear)")

if __name__=="__main__": main()
