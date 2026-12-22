// Exact feature-by-feature intersections. No capture-by-capture matrix.
#include <cstdint>
#include <cstddef>
#include <omp.h>
extern "C" void intersections(const uint64_t* bits, uint32_t* out, int features, int words, int threads) {
  omp_set_num_threads(threads);
  #pragma omp parallel for schedule(dynamic, 8)
  for (int i=0;i<features;i++) {
    const uint64_t* a=bits+(size_t)i*words;
    for(int j=i;j<features;j++) {
      const uint64_t* b=bits+(size_t)j*words;
      uint32_t n=0;
      for(int k=0;k<words;k++) n+=__builtin_popcountll(a[k]&b[k]);
      out[(size_t)i*features+j]=n; out[(size_t)j*features+i]=n;
    }
  }
}
