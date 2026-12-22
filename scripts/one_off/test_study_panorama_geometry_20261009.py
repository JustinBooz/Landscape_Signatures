#!/usr/bin/env python3
"""Known-answer full-sphere direction field, with independent explicit rotations."""
import json,math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stitch_study_temporal_panoramas_20261009 import project,DEST
from streetlevel.lookaround.panorama import CameraMetadata,LensProjection,OrientedPosition

def rx(a):
    c,s=math.cos(a),math.sin(a);return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def ry(a):
    c,s=math.cos(a),math.sin(a);return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rz(a):
    c,s=math.cos(a),math.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def run():
    calibration=json.loads(next(DEST.glob('*.json')).read_text())['calibration']
    cameras=[CameraMetadata(LensProjection(**c['lens_projection']),OrientedPosition(**c['position'])) for c in calibration]
    errors=[]
    for heading,pitch,roll in [(0.,0.,0.),(.7,.12,-.08),(2.3,-.17,.13)]:
        R=ry(heading)@rx(pitch)@rz(roll);faces=[]
        for i,c in enumerate(cameras):
            f,p=c.lens_projection,c.position;n=512
            phi=p.yaw-f.fov_s/2-math.pi/2+(np.arange(n)+.5)/n*f.fov_s
            theta=math.pi/2-f.fov_h/2-f.cy+(np.arange(n)+.5)/n*f.fov_h
            v=np.stack(np.broadcast_arrays(np.cos(phi)[None,:]*np.sin(theta)[:,None],np.cos(theta)[:,None],np.sin(phi)[None,:]*np.sin(theta)[:,None]),-1)
            if i>=4:v=v@(rz(-p.roll)@rx(-p.pitch)).T
            v=v@R.T;faces.append(np.round((v+1)*127.5).astype(np.uint8))
        result,coverage=project(faces,cameras,heading,pitch,roll,width=512)
        b=((np.arange(512)+.5)/512-.5)*2*math.pi;e=(.5-(np.arange(256)+.5)/256)*math.pi
        direction=np.stack(np.broadcast_arrays(-np.sin(b)[None,:]*np.cos(e)[:,None],np.sin(e)[:,None],np.cos(b)[None,:]*np.cos(e)[:,None]),-1)
        expected=(direction+1)*127.5;err=np.abs(result.astype(float)-expected)
        assert coverage.all();assert err.max()<1.6,(heading,err.max());errors.append(float(err.max()))
    print(json.dumps(dict(passed=True,independent_full_sphere_direction_field=True,all_six_cameras=True,poses=3,maximum_rgb_error=errors,uncovered_pixels=0)))
if __name__=='__main__':run()
