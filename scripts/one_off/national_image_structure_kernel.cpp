#include <cstdint>
#include <cstddef>
#include <omp.h>
extern "C" {
// Each thread owns whole axes, so histogram updates need no atomics.
void histogram(const uint16_t* x,const uint8_t* s,uint32_t* h,int n,int d,int ns,int threads){
  #pragma omp parallel for num_threads(threads) schedule(static)
  for(int a=0;a<d;a++)for(int r=0;r<n;r++){
    uint16_t b=x[(size_t)r*d+a];
    uint16_t k=(b&0x8000)?(uint16_t)~b:(uint16_t)(b^0x8000);
    ++h[((size_t)s[r]*d+a)*65536+k];
  }
}
void intersections(const uint64_t* bits,uint32_t* out,int m,int words,int threads){
  #pragma omp parallel for num_threads(threads) schedule(dynamic,8)
  for(int a=0;a<m;a++)for(int b=a;b<m;b++){
    uint32_t n=0;const uint64_t* x=bits+(size_t)a*words;const uint64_t* y=bits+(size_t)b*words;
    for(int k=0;k<words;k++)n+=__builtin_popcountll(x[k]&y[k]);
    out[(size_t)a*m+b]=n;out[(size_t)b*m+a]=n;
  }
}
// Rank-normal moments for nominated raw axes; each thread owns a pair.
// z is a bounded row-major transformed tile; strata may include geographic half.
void moments(const float* z,const uint8_t* s,const int32_t* pairs,double* out,int n,int d,int p,int ns,int threads){
  #pragma omp parallel for num_threads(threads) schedule(static)
  for(int j=0;j<p;j++){
    int a=pairs[2*j],b=pairs[2*j+1];double* v=out+(size_t)j*ns*5;
    for(int i=0;i<n;i++){
      double x=z[(size_t)i*d+a],y=z[(size_t)i*d+b];double* q=v+(size_t)s[i]*5;
      q[0]+=x;q[1]+=y;q[2]+=x*x;q[3]+=y*y;q[4]+=x*y;
    }
  }
}
}
