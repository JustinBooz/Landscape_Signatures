#include <cstdint>
#include <cstddef>
#include <vector>
#include <omp.h>
extern "C" {
void fourway(const uint64_t* bits,const int32_t* four,uint32_t* out,int words,int p,int threads){
  #pragma omp parallel for num_threads(threads) schedule(dynamic,8)
  for(int j=0;j<p;j++){
    const uint64_t* a=bits+(size_t)four[j*4]*words;const uint64_t* b=bits+(size_t)four[j*4+1]*words;
    const uint64_t* c=bits+(size_t)four[j*4+2]*words;const uint64_t* d=bits+(size_t)four[j*4+3]*words;
    uint32_t n=0;for(int w=0;w<words;w++)n+=__builtin_popcountll(a[w]&b[w]&c[w]&d[w]);out[j]=n;
  }
}
void normal_moments(const float* z,const uint8_t* strata,const int32_t* pairs,double* out,int n,int d,int p,int ns,int threads){
  #pragma omp parallel for num_threads(threads) schedule(static)
  for(int j=0;j<p;j++){
    const float* a=z+(size_t)pairs[2*j]*n;const float* b=z+(size_t)pairs[2*j+1]*n;
    double* dst=out+(size_t)j*ns*5;
    for(int r=0;r<n;r++){double x=a[r],y=b[r];double* q=dst+(size_t)strata[r]*5;
      q[0]+=x;q[1]+=y;q[2]+=x*x;q[3]+=y*y;q[4]+=x*y;
    }
  }
}
// Stratum counts by bit intersections; costs no scan over individual images.
void joint_strata(const uint64_t* bits,const uint64_t* smasks,const int32_t* pairs,uint32_t* out,int words,int p,int ns,int threads){
  #pragma omp parallel for num_threads(threads) schedule(dynamic,8)
  for(int j=0;j<p;j++){
    const uint64_t* a=bits+(size_t)pairs[2*j]*words;const uint64_t* b=bits+(size_t)pairs[2*j+1]*words;
    for(int s=0;s<ns;s++){const uint64_t* m=smasks+(size_t)s*words;uint32_t n=0;
      for(int w=0;w<words;w++)n+=__builtin_popcountll(a[w]&b[w]&m[w]);
      out[(size_t)j*ns+s]=n;
    }
  }
}
// Full primary-mask recurrence. Thread-local stamps give exact unique capture
// and acquisition-group counts without sorting memberships for every pair.
void recurrence(const uint64_t* bits,const int32_t* pairs,const int32_t* blocks,const int32_t* caps,const int32_t* groups,
                uint32_t* block_counts,uint32_t* stats,int words,int p,int nb,int nc,int ng,int threads){
  #pragma omp parallel num_threads(threads)
  {
    std::vector<int32_t> cap_seen(nc,-1),group_seen(ng,-1);
    std::vector<uint32_t> group_n(ng,0);
    #pragma omp for schedule(dynamic,4)
    for(int j=0;j<p;j++){
      const uint64_t* a=bits+(size_t)pairs[2*j]*words;const uint64_t* b=bits+(size_t)pairs[2*j+1]*words;
      uint32_t unique_c=0,unique_g=0,max_g=0,total=0;
      uint32_t* bc=block_counts+(size_t)j*nb;
      for(int w=0;w<words;w++){
        uint64_t v=a[w]&b[w];
        while(v){int k=__builtin_ctzll(v);size_t r=(size_t)w*64+k;v&=v-1;
          ++total;int bl=blocks[r],c=caps[r],g=groups[r];
          if(bl>=0)++bc[bl];
          if(c>=0&&cap_seen[c]!=j){cap_seen[c]=j;++unique_c;}
          if(g>=0){if(group_seen[g]!=j){group_seen[g]=j;group_n[g]=0;++unique_g;}uint32_t gn=++group_n[g];if(gn>max_g)max_g=gn;}
        }
      }
      stats[(size_t)j*4]=total;stats[(size_t)j*4+1]=unique_c;stats[(size_t)j*4+2]=unique_g;stats[(size_t)j*4+3]=max_g;
    }
  }
}
}
