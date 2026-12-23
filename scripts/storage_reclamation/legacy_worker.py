"""Wait for durable parent ownership recording before executing a legacy command."""
import os
import sys

if __name__=='__main__':
    if sys.stdin.buffer.read(1)!=b'G':raise SystemExit(77)
    if len(sys.argv)<2:raise SystemExit(78)
    os.execvp(sys.argv[1],sys.argv[1:])
