"""Resume unchanged geometry instrument; retain native evidence if a bound fails."""
import inspect,pickle,threading,time
from pathlib import Path
import numpy as np
import national_study_geometry_20261007 as module
from assemble_study_population_20261007 import DEFAULT_OUT,digest,dump
_original=module.bounded_sums

def checked(grid,points,radii,origin,step,delta):
    try:return _original(grid,points,radii,origin,step,delta)
    except ValueError:
        caller=inspect.currentframe().f_back.f_locals
        record=dict(grid=grid,points=points,radii=radii,origin=origin,step=step,delta=delta,
                    name=caller.get('name'),tile=[caller.get('tx'),caller.get('ty')],
                    geometries=caller.get('geom'),records=caller.get('records'))
        directory=DEFAULT_OUT/'geometry_diagnostics';directory.mkdir(exist_ok=True)
        target=directory/f"failure_{time.time_ns()}_{threading.get_ident()}.pkl"
        with target.open('wb') as file:pickle.dump(record,file)
        print('Retained failed numerical-bound inputs: '+str(target),flush=True)
        raise
if __name__=='__main__':
    directory=DEFAULT_OUT/'geometry_diagnostics';directory.mkdir(exist_ok=True)
    dump(directory/'resume_instrument.json',dict(wrapper_sha256=digest(__file__),unchanged_implementation_sha256=digest(module.__file__),change='Failure evidence logging only; no measurement or checkpoint changes'))
    module.bounded_sums=checked
    module.main()
