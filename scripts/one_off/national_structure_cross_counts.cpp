#include <cstdint>
#include <cstddef>
#include <omp.h>
extern "C" void cross_intersections(const uint64_t* A,const uint64_t* B,uint32_t* out,int na,int nb,int words) {
 omp_set_num_threads(4);
 #pragma omp parallel for schedule(dynamic,4)
 for(int i=0;i<na;i++) for(int j=0;j<nb;j++) {
  const uint64_t* a=A+(size_t)i*words;const uint64_t* b=B+(size_t)j*words;uint32_t n=0;
  for(int k=0;k<words;k++)n+=__builtin_popcountll(a[k]&b[k]);
  out[(size_t)i*nb+j]=n;
 }
}
