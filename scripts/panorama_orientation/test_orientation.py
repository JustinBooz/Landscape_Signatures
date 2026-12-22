"""Focused convention, global-search and unsupported-scene checks."""
import numpy as np
from orientation import circular_error, score_curve, fit


def test_global_shift_and_wrap():
    # Deliberately asymmetric synthetic roof silhouette, three known rotations.
    w=360;cols=np.arange(10,310);rows=np.zeros(w,dtype=int)
    rows[cols]=(30+11*np.sin(cols*.083)+5*np.cos(cols*.037)).astype(int)
    for shift in [0,137,359]:
        edt=np.ones((70,w))*6
        edt[rows[cols],(cols+shift)%w]=0
        curve=score_curve(edt,cols,rows)
        assert np.argmin(curve)==shift
        # Image centre points opposite the shift from a north-centred render.
        heading=(-shift)%360
        assert circular_error(heading,360-shift)<1e-10


def test_no_geometry_is_explicit_failure():
    result,debug=fit(np.zeros((360,720,3),np.uint8),np.empty((0,3)),np.array([],dtype=int),2600000,1200000)
    assert result['status']=='missing_ground' and debug is None


def test_perspective_photo_is_not_silently_a_panorama():
    result,debug=fit(np.zeros((360,480,3),np.uint8),np.empty((0,3)),np.array([],dtype=int),2600000,1200000)
    assert result['status']=='image_invalid' and debug is None
