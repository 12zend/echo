import numpy as np,sys,struct,zlib
# Independent check for reports/l6/L6-0003.md: a small stochastic ray tracer that shares no code with echo.
# Sunlight through a straight cylindrical glass of water, irradiance on the table at three wavelengths.
# Usage: python glass_independent_trace.py <output directory>  (needs numpy)
rng=np.random.default_rng(1)
Ro,Ri,H,B=4.0,3.7,9.0,0.6
N={'r':(1.3310,1.5145),'g':(1.3345,1.5185),'b':(1.3400,1.5253)} # water, BK7 at ~650,546,450 nm
def med(p,fill):
    r=np.hypot(p[:,0],p[:,1]);z=p[:,2];m=np.zeros(len(p),int)
    s=(r<Ro)&(z>0)&(z<H); w=s&(r<Ri)&(z>B)
    m[s]=2;m[w]=0;m[w&(z<fill)]=1;return m
def trace(alt,fill,c,n=1500000):
    nw,ng=N[c];idx=np.array([1.0,nw,ng])
    a=np.radians(alt);d0=np.array([-np.cos(a),0,-np.sin(a)])
    u=rng.uniform(-Ro*1.02,Ro*1.02,n);X=H/np.tan(a)
    x=rng.uniform(-Ro-.2,Ro+.2+X,n)   # plane z=H+eps, uniform
    x=x-0; p=np.stack([x-0,u,np.full(n,H+.01)],1); p[:,0]=rng.uniform(-Ro-.2,Ro+.2+X,n)
    d=np.tile(d0,(n,1));out=[];hit=np.zeros(n,bool);w=np.ones(n)
    for k in range(24):
        T=np.full(len(p),np.inf);Nn=np.zeros_like(p)
        for R in(Ro,Ri):
            A=d[:,0]**2+d[:,1]**2;Bq=p[:,0]*d[:,0]+p[:,1]*d[:,1];C=p[:,0]**2+p[:,1]**2-R*R;D=Bq*Bq-A*C
            ok=(D>0)&(A>1e-14)
            for s in(-1,1):
                t=np.where(ok,(-Bq+s*np.sqrt(np.maximum(D,0)))/np.maximum(A,1e-14),np.inf);q=p[:,2]+np.where(np.isfinite(t),t,0)*d[:,2]
                lo=0 if R==Ro else B
                g=ok&(t>1e-7)&(q>lo)&(q<H)&(t<T);T[g]=t[g]
                e=p[g]+t[g][:,None]*d[g];Nn[g]=np.stack([e[:,0]/R,e[:,1]/R,0*e[:,0]],1)
        for z,rl,rh in((0,0,Ro),(H,Ri,Ro),(B,0,Ri),(fill,0,Ri)):
            with np.errstate(divide='ignore',invalid='ignore'): t=(z-p[:,2])/d[:,2]
            t=np.where(np.isfinite(t),t,np.inf);tt=np.where(np.isfinite(t),t,0);r=np.hypot(p[:,0]+tt*d[:,0],p[:,1]+tt*d[:,1])
            g=(t>1e-7)&(r<rh)&(r>rl)&(t<T);T[g]=t[g];Nn[g]=(0,0,1)
        miss=~np.isfinite(T)
        down=miss&(d[:,2]<0)
        t=-p[down,2]/d[down,2];e=p[down]+t[:,None]*d[down]
        out.append(np.concatenate([e[:,:2],np.where(hit[down],1,0)[:,None]],1))
        base=np.zeros(len(p),bool)
        # base: light reaching z=0 from inside is absorbed by the table under the glass
        k2=~miss; q=p[:,2]+np.where(k2,T,0)*d[:,2]; k2&=~((np.abs(q)<1e-9)&(d[:,2]<0)&(np.hypot(p[:,0],p[:,1])<Ro+1e-6))
        p,d,T,Nn,hit=p[k2],d[k2],T[k2],Nn[k2],hit[k2]
        if len(p)==0:break
        q=p+T[:,None]*d;n1=idx[med(q-1e-6*d,fill)];n2=idx[med(q+1e-6*d,fill)]
        c1=-(d*Nn).sum(1);fl=c1<0;Nn[fl]*=-1;c1=np.abs(c1);e=n1/n2;s2=e*e*(1-c1*c1);tir=s2>=1;c2=np.sqrt(np.maximum(1-s2,0))
        rs=(n1*c1-n2*c2)/(n1*c1+n2*c2);rp=(n2*c1-n1*c2)/(n2*c1+n1*c2);F=np.where(tir,1,.5*(rs*rs+rp*rp))
        ref=rng.random(len(p))<F
        d=np.where(ref[:,None],d+2*c1[:,None]*Nn,e[:,None]*d+(e*c1-c2)[:,None]*Nn);d/=np.linalg.norm(d,axis=1)[:,None]
        p=q;hit=hit|(n1!=n2)
    return np.concatenate(out),n/((2*Ro*1.02)*(2*(Ro+.2)+X))
def png(f,im):
    h,w,_=im.shape;raw=b''.join(b'\0'+im[i].tobytes() for i in range(h));c=lambda t,d:struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d))
    open(f,'wb').write(b'\x89PNG\r\n\x1a\n'+c(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+c(b'IDAT',zlib.compress(raw))+c(b'IEND',b''))
rows=[]
for fill in(6.0,8.7):
    row=[]
    for alt in(12,20,25,35):
        im=[]
        for c in'rgb':
            e,dens=trace(alt,fill,c);dx=.08
            h,_,_=np.histogram2d(e[:,1],e[:,0],bins=[np.arange(-6,6.01,dx),np.arange(-20,4.01,dx)]);im.append(h/(dens*dx*dx))
        I=np.stack(im,-1);np.save(f'{sys.argv[1]}/g_{fill}_{alt}.npy',I)
        row.append((np.clip(I/2.5,0,1)**(1/2.2)*255).astype(np.uint8))
    rows.append(np.concatenate(row,0))
png(sys.argv[1]+'/glass.png',np.concatenate(rows,1))
