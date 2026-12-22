#!/usr/bin/env python3
"""Read provider cooldowns without loading the acquisition/catalogue runtime."""
import argparse
import math
import sqlite3
import time


def cooldown_seconds(db, provider=None, current_time=None):
    current_time = time.time() if current_time is None else current_time
    if provider is not None:
        rows = db.execute('select value from state where key=?', ('not_before:'+provider,))
    else:
        rows = db.execute("select value from state where key like 'not_before:%'")
    waits = [max(0, math.ceil(float(r[0])-current_time)) for r in rows]
    return min((s for s in waits if s > 0), default=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database')
    parser.add_argument('--provider')
    args = parser.parse_args()
    with sqlite3.connect('file:'+args.database+'?mode=ro', uri=True) as db:
        print(cooldown_seconds(db, args.provider))


if __name__ == '__main__':
    main()
