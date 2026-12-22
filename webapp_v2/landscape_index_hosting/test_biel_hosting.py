"""Biel routes retain Access authentication and private keys without upload quotas."""
import http.client,json,threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from test_hosting import make_verifier,access_token,SECRET
from gateway import Gateway,route_allowed

class Biel(BaseHTTPRequestHandler):
    seen=[]
    def log_message(self,*a):pass
    def answer(self):
        raw=self.rfile.read(int(self.headers.get('Content-Length','0')))
        self.seen.append((self.command,self.path,dict(self.headers),raw))
        data=b'png' if self.path.endswith('crop.png') else b'{}'
        self.send_response(200);self.send_header('Content-Type','image/png' if data==b'png' else 'application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    do_GET=do_POST=do_DELETE=answer

def test_biel_shared_gate_and_keys():
    upstream=ThreadingHTTPServer(('127.0.0.1',0),Biel)
    gateway=Gateway(('127.0.0.1',0),1,SECRET,access_verifier=make_verifier(),biel_port=upstream.server_port)
    for s in (upstream,gateway):threading.Thread(target=s.serve_forever,daemon=True).start()
    ident={'X-Landscape-Origin-Key':SECRET,'X-Landscape-Access-Jwt':access_token()}
    def call(method,path,body=None,headers=None):
        c=http.client.HTTPConnection('127.0.0.1',gateway.server_port,timeout=3);c.request(method,path,body,headers or {});r=c.getresponse();out=(r.status,r.read());c.close();return out
    try:
        p='/api/biel/v1/uploads/'+'a'*32+'/crop.png'
        assert call('GET',p)[0]==403
        assert call('GET',p,headers={'X-Landscape-Origin-Key':SECRET})[0]==403
        good={**ident,'X-Upload-Key':'k'*32}
        assert call('GET',p,headers=good)==(200,b'png')
        assert Biel.seen[-1][2]['X-Upload-Key']=='k'*32
        assert 'X-Landscape-Access-Jwt' not in Biel.seen[-1][2]
        q={**good,'Content-Type':'application/json'}
        assert call('POST','/api/biel/v1/search',b'{"query":{"upload":"abc"}}',q)[0]==200
        assert call('POST','/api/biel/v1/map/model',b'x'*16385,q)[0]==413
        assert call('DELETE','/api/biel/v1/jobs/'+'a'*32,headers=good)[0]==200
        for _ in range(20):assert call('POST','/api/biel/v1/uploads',b'fixture',{**ident,'Content-Type':'image/jpeg'})[0]==200
        for p in ['/api/biel/v1/uploads/../secret','/api/biel/v1/admin','/api/biel/v1/jobs/../../secret']:
            assert not route_allowed('GET',p)
    finally:
        for s in(gateway,upstream):s.shutdown();s.server_close()
