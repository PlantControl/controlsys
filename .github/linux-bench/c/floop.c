#include <complex.h>
#include <stdlib.h>
#include <stddef.h>
typedef double complex z; typedef double d;
#ifdef FORT
void tb05ad_(const char*,const char*,int*,int*,int*,z*,d*,int*,d*,int*,d*,int*,d*,z*,int*,d*,d*,z*,int*,int*,d*,int*,z*,int*,int*,size_t,size_t);
#else
int slicot_tb05ad(char,char,int,int,int,z,d*,int,d*,int,d*,int,d*,z*,int,d*,d*,z*,int,d*,int,z*,int);
#endif
int floop(int n,int m,int p,d*a,d*b,d*c,const d*dd,const d*om,int nf,z*out){
  int l=66*n,lz=n*n,info=0; d rc,*ev=malloc(16*n),*w=malloc(8*l); z*h=malloc(16*n*m),*zw=malloc(16*lz); int*iw=malloc(4*n);
  for(int k=0;k<nf&&!info;k++){ z f=om[k]*I; char t=k?'H':'G'; z*g=out+k*p*m;
#ifdef FORT
    tb05ad_("N",&t,&n,&m,&p,&f,a,&n,b,&n,c,&p,&rc,g,&p,ev,ev+n,h,&n,iw,w,&l,zw,&lz,&info,1,1);
#else
    info=slicot_tb05ad('N',t,n,m,p,f,a,n,b,n,c,p,&rc,g,p,ev,ev+n,h,n,w,l,zw,lz);
#endif
    for(int i=0;i<p*m;i++) g[i]+=dd[i]; }
  free(ev);free(w);free(h);free(zw);free(iw); return info; }
