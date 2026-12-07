// Fixed-row-degree Curveball trades. Pairing is independent of matrix state.
// Each sweep visits random disjoint row pairs. Common neighbors stay fixed;
// the symmetric difference is uniformly partitioned into equal-sized parts.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
extern "C" int curveball(int32_t* ids, int64_t n, int m, int sweeps, uint64_t seed) {
    if (m<1 || m>64 || n<1 || sweeps<0) return -1;
    std::mt19937_64 rng(seed);
    std::vector<int64_t> order(n);
    std::iota(order.begin(),order.end(),0);
    for(int sweep=0;sweep<sweeps;++sweep){
        std::shuffle(order.begin(),order.end(),rng);
        for(int64_t row=0;row+1<n;row+=2){
            int32_t *a=ids+order[row]*m,*b=ids+order[row+1]*m;
            int32_t common[64],unique[128];int nc=0,nu=0,i=0,j=0;
            while(i<m && j<m){
                if(a[i]==b[j]){common[nc++]=a[i];++i;++j;}
                else if(a[i]<b[j]) unique[nu++]=a[i++];
                else unique[nu++]=b[j++];
            }
            while(i<m) unique[nu++]=a[i++];
            while(j<m) unique[nu++]=b[j++];
            std::shuffle(unique,unique+nu,rng);
            std::copy(common,common+nc,a);std::copy(common,common+nc,b);
            int q=m-nc;
            std::copy(unique,unique+q,a+nc);std::copy(unique+q,unique+nu,b+nc);
            std::sort(a,a+m);std::sort(b,b+m);
        }
    }
    return 0;
}
// General fixed-margin variant for unequal nonzero row degrees.
extern "C" int curveball_ragged(int32_t* ids, const int64_t* ptr, int64_t n, int sweeps, uint64_t seed) {
    if(n<1 || sweeps<0) return -1;
    for(int64_t i=0;i<n;++i) if(ptr[i+1]-ptr[i]>64 || ptr[i+1]<ptr[i])return -1;
    std::mt19937_64 rng(seed);std::vector<int64_t> order(n);std::iota(order.begin(),order.end(),0);
    for(int sweep=0;sweep<sweeps;++sweep){
        std::shuffle(order.begin(),order.end(),rng);
        for(int64_t row=0;row+1<n;row+=2){
            auto ia=order[row],ib=order[row+1];int ma=ptr[ia+1]-ptr[ia],mb=ptr[ib+1]-ptr[ib];
            int32_t *a=ids+ptr[ia],*b=ids+ptr[ib];
            int32_t common[64],unique[128];int nc=0,nu=0,i=0,j=0;
            while(i<ma && j<mb){
                if(a[i]==b[j]){common[nc++]=a[i];++i;++j;}
                else if(a[i]<b[j])unique[nu++]=a[i++];else unique[nu++]=b[j++];
            }
            while(i<ma)unique[nu++]=a[i++];while(j<mb)unique[nu++]=b[j++];
            std::shuffle(unique,unique+nu,rng);std::copy(common,common+nc,a);std::copy(common,common+nc,b);
            int q=ma-nc;std::copy(unique,unique+q,a+nc);std::copy(unique+q,unique+nu,b+nc);
            std::sort(a,a+ma);std::sort(b,b+mb);
        }
    }
    return 0;
}
