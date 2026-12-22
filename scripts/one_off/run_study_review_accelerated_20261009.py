#!/usr/bin/env python3
"""Use the verified read-only metadata cache for an unchanged review stage."""
import runpy,sys
import study_score_reader_acceleration_20261009 as reader
reader.install()
target=sys.argv.pop(1)
runpy.run_path(target,run_name='__main__')
