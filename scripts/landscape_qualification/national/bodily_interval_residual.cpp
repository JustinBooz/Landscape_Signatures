// Outward-rounded long-double intervals for the unchanged mixed equations.
// Compile without fast-math or contraction. Each elementary result is enclosed
// by nextafterl in both directions; no statistical error estimate is used.
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <algorithm>
#include <omp.h>
using ld = long double;
struct I { ld l,h; };
static ld dn(ld x) { return nextafterl(x,-INFINITY); }
static ld up(ld x) { return nextafterl(x,INFINITY); }
static I pt(double x) { return {(ld)x,(ld)x}; }
static I add(I a,I b) { return {dn(a.l+b.l),up(a.h+b.h)}; }
static I sub(I a,I b) { return {dn(a.l-b.h),up(a.h-b.l)}; }
static I mul(I a,I b) {
    ld p[]={a.l*b.l,a.l*b.h,a.h*b.l,a.h*b.h};
    return {dn(*std::min_element(p,p+4)),up(*std::max_element(p,p+4))};
}
static I sq(I a) {
    ld lo=(a.l<=0 && a.h>=0)?0:std::min(a.l*a.l,a.h*a.h);
    return {lo==0?0:dn(lo),up(std::max(a.l*a.l,a.h*a.h))};
}
static I divide_positive(I a,I b) {
    return mul(a,{dn(1/b.h),up(1/b.l)});
}
static void store(I a,double* value,double* error) {
    double v=(double)(a.l+(a.h-a.l)/2);
    ld e=std::max(fabsl((ld)v-a.l),fabsl(a.h-(ld)v));
    *value=v; *error=nextafter((double)up(e),INFINITY);
}
struct CSR {const int32_t* p;const int32_t* j;const double* a;};
static double dev(int i,const double* u,const int32_t* root) {
    return root[i]==i?0:u[i];
}
static I field(int i,const double* u,const int32_t* root) {
    return add(pt(u[root[i]]),pt(dev(i,u,root)));
}
static I dot_field(int i,CSR A,const double* u,const int32_t* root) {
    I s=pt(0);
    for(int p=A.p[i];p<A.p[i+1];++p) s=add(s,mul(pt(A.a[p]),field(A.j[p],u,root)));
    return s;
}
static I dot_plain(int i,CSR A,const double* z) {
    I s=pt(0);
    for(int p=A.p[i];p<A.p[i+1];++p) s=add(s,mul(pt(A.a[p]),pt(z[A.j[p]])));
    return s;
}
static I stiffness(int i,CSR S,const double* v,const int32_t* root,bool structured) {
    I s=pt(0); double vi=structured?dev(i,v,root):v[i];
    for(int p=S.p[i];p<S.p[i+1];++p) if(S.j[p]!=i) {
        double vj=structured?dev(S.j[p],v,root):v[S.j[p]];
        s=add(s,mul(pt(-S.a[p]),sub(pt(vi),pt(vj))));
    }
    return s;
}
extern "C" int interval_mantissa() { return LDBL_MANT_DIG; }
extern "C" int residual_interval(
 int n, const int32_t* mp,const int32_t* mj,const double* ma,
 const int32_t* sp,const int32_t* sj,const double* sa,
 const int32_t* rp,const int32_t* rj,const double* ra,
 const int32_t* root,const double* u,const double* w,const double* b,
 const double* mass_row_upper,double kappa,double lambda,
 double* out,double* energy_lower,int threads) {
 if(LDBL_MANT_DIG<64 || threads<1 || threads>64) return 1;
 CSR M{mp,mj,ma},S{sp,sj,sa},R{rp,rj,ra};
 I k2=sq(pt(kappa)),lam=pt(lambda);
 ld gv=sqrtl((ld)lambda); I g{dn(dn(gv)),up(up(gv))};
 I k4=sq(k2),two=pt(2);
 I totals[64]; for(int j=0;j<64;++j) totals[j]=pt(0);
 int failed=0;
 #pragma omp parallel num_threads(threads) reduction(|:failed)
 {
 int tid=omp_get_thread_num(); I energy=pt(0);
 #pragma omp for schedule(static)
 for(int i=0;i<n;++i) {
    I x=field(i,u,root),mx=dot_field(i,M,u,root),rx=dot_field(i,R,u,root);
    I sx=stiffness(i,S,u,root,true),sw=stiffness(i,S,w,root,false);
    I mw=dot_plain(i,M,w);
    I s1=sub(sub(sub(sub(pt(b[i]),rx),mul(mul(mul(two,lam),k2),sx)),mul(mul(lam,k4),mx)),mul(g,sw));
    I s2=sub(mul(g,sx),mw);
    I r1=add(s1,mul(mul(g,k2),s2));
    store(r1,out+i,out+n+i); store(s2,out+2*n+i,out+3*n+i);
    // x'Sx uses edge differences, avoiding cancellation of node products.
    I se=pt(0); double di=dev(i,u,root);
    for(int p=sp[i];p<sp[i+1];++p) if(sj[p]!=i) {
      if(root[i]!=root[sj[p]] || sa[p]>0) failed=1;
      se=add(se,mul(pt(-sa[p]),sq(sub(pt(di),pt(dev(sj[p],u,root))))));
    }
    se=mul(pt(.5),se);
    // M <= diag(M*1) implies Sx'M^-1 Sx >= sum(Sx_i^2 / row_i).
    I sl=divide_positive(sq(sx),pt(mass_row_upper[i]));
    I e=add(mul(x,rx),mul(lam,add(add(mul(mul(two,k2),se),mul(k4,mul(x,mx))),sl)));
    energy=add(energy,e);
    if(!std::isfinite(out[i]) || !std::isfinite(out[n+i]) ||
       !std::isfinite(out[2*n+i]) || !std::isfinite(out[3*n+i])) failed=1;
 }
 totals[tid]=energy;
 }
 I all=pt(0); for(int t=0;t<threads;++t) all=add(all,totals[t]);
 // Only the lower side of the inequality is claimed for the energy.
 *energy_lower=nextafter((double)all.l,-INFINITY);
 if(!std::isfinite(*energy_lower)) failed=1;
 return failed;
}
extern "C" int bz_interval(int n,const int32_t* mp,const int32_t* mj,const double* ma,
 const int32_t* sp,const int32_t* sj,const double* sa,const double* z,
 double kappa,double* out,int threads) {
 if(LDBL_MANT_DIG<64 || threads<1 || threads>64) return 1;
 CSR M{mp,mj,ma},S{sp,sj,sa}; I k2=sq(pt(kappa)); int failed=0;
 #pragma omp parallel for num_threads(threads) schedule(static) reduction(|:failed)
 for(int i=0;i<n;++i) {
   I bz=add(stiffness(i,S,z,nullptr,false),mul(k2,dot_plain(i,M,z)));
   store(bz,out+i,out+n+i);
   if(!std::isfinite(out[i]) || !std::isfinite(out[n+i])) failed=1;
 }
 return failed;
}
