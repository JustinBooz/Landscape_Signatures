#!/usr/bin/env python3
"""Known-answer source-byte parity for the review's bounded tar stream buffer."""
import io,tarfile,hashlib

def main():
    buffer=io.BytesIO();expected={}
    with tarfile.open(fileobj=buffer,mode='w') as tar:
        for i,size in enumerate([0,1,511,512,513,10000,262143,262145,3000000]):
            payload=(bytes(range(256))*((size+255)//256))[:size]
            name='long-name-'*20+str(i);member=tarfile.TarInfo(name);member.size=size
            tar.addfile(member,io.BytesIO(payload));expected[name]=hashlib.sha256(payload).hexdigest()
    for size in [8*1024*1024,256*1024]:
        with tarfile.open(fileobj=io.BytesIO(buffer.getvalue()),mode='r|',bufsize=size) as tar:
            found={m.name:hashlib.sha256(tar.extractfile(m).read()).hexdigest() for m in tar}
        assert found==expected
    print('PASS: tar source-byte parity across buffer sizes, empty/large members, 512-byte boundaries and long PAX names')
if __name__=='__main__':main()
