#!/usr/bin/env python3
"""Makes opus/*.opus (synthetic voices) with libopus and prints the lines of `FIXTURES` in opus_test.rs.

gen_opus_fixtures.py OPUS_SOURCE_DIR   (libopus 1.5.2 built there with:
  ./configure --disable-shared --disable-extra-programs --disable-asm --disable-rtcd --disable-intrinsics CC=clang && make)"""
import array, math, os, random, struct, subprocess, sys, tempfile

REF = r"""
// ref dec PACKETS OUT.s16 | ref enc IN.s16 PACKETS rate ch bitrate bandwidth(1101..) frame_ms mode(0 auto 1000 silk 1001 hybrid) fec dtx
#include <opus.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int c,char**v){int e; if(!strcmp(v[1],"dec")){OpusDecoder*d=opus_decoder_create(16000,1,&e);FILE*f=fopen(v[2],"rb"),*o=fopen(v[3],"wb");unsigned n;static unsigned char b[1<<16];static short p[5760*2];
 while(fread(&n,4,1,f)==1){fread(b,1,n,f);int r=opus_decode(d,b,n,p,5760,0);if(r<0){fprintf(stderr,"err %d\n",r);return 1;}fwrite(p,2,r,o);}return 0;}
 int rate=atoi(v[4]),ch=atoi(v[5]),br=atoi(v[6]),bw=atoi(v[7]),ms=atoi(v[8]),mode=atoi(v[9]),fec=atoi(v[10]),dtx=atoi(v[11]);
 OpusEncoder*s=opus_encoder_create(rate,ch,OPUS_APPLICATION_VOIP,&e);opus_encoder_ctl(s,OPUS_SET_BITRATE(br));opus_encoder_ctl(s,OPUS_SET_BANDWIDTH(bw));if(mode)opus_encoder_ctl(s,11002,mode) /* OPUS_SET_FORCE_MODE */;
 opus_encoder_ctl(s,OPUS_SET_INBAND_FEC(fec));opus_encoder_ctl(s,OPUS_SET_PACKET_LOSS_PERC(fec?20:0));opus_encoder_ctl(s,OPUS_SET_DTX(dtx));if(ch==2)opus_encoder_ctl(s,OPUS_SET_FORCE_CHANNELS(2));
 FILE*f=fopen(v[2],"rb"),*o=fopen(v[3],"wb");int n=rate*ms/1000;static short p[5760*2];static unsigned char b[4000];
 while(fread(p,2*ch,n,f)==(size_t)n){int r=opus_encode(s,p,n,b,4000);if(r<0)return 1;fwrite(&r,4,1,o);fwrite(b,1,r,o);}return 0;}
"""
def crc(b):
    c=0
    for x in b:
        c^=x<<24
        for _ in range(8): c=(c<<1^0x04c11db7 if c>>31 else c<<1)&0xffffffff
    return c
def ms48(p):
    c=p[0]>>3
    d=[480,960,1920,2880][c%4] if c<12 else [480,960][c%2] if c<16 else [120,240,480,960][c%4]
    return d*([1,2,2][p[0]&3] if p[0]&3<3 else p[1]&63)
def ogg(ps,ch=1,skip=0,trim=0,name=b'test'):
    out=[];seq=0
    def page(pk,flags,gran):
        nonlocal seq
        seg=b''.join(b'\xff'*(len(p)//255)+bytes([len(p)%255]) for p in pk)
        assert len(seg)<256
        h=b'OggS\0'+bytes([flags])+struct.pack('<qII',gran,7,seq);seq+=1
        t=bytes([len(seg)])+seg+b''.join(pk);x=h+b'\0\0\0\0'+t
        return h+struct.pack('<I',crc(x))+t
    out.append(page([b'OpusHead\1'+bytes([ch])+struct.pack('<HIhB',skip,16000,0,0)],2,0))
    out.append(page([b'OpusTags'+struct.pack('<I',len(name))+name+b'\0\0\0\0'],0,0))
    g=0;i=0
    while i<len(ps):
        pk=[];s=0
        while i<len(ps) and s+len(ps[i])//255+1<200: pk.append(ps[i]);s+=len(ps[i])//255+1;g+=ms48(ps[i]);i+=1
        last=i==len(ps)
        out.append(page(pk,4 if last else 0,g-(trim if last else 0)))
    return b''.join(out)
def unpack(b,be=False):
    r=[];p=0
    while p<len(b):
        n,=struct.unpack('>I' if be else '<I',b[p:p+4]);p+=8 if be else 4
        r.append(b[p:p+n]);p+=n
    return r
def speech(rate,sec,ch=1,gap=None,seed=1):
    r=random.Random(seed);out=array.array('h');st=[[0,0] for _ in range(4)];ph=0
    for i in range(int(rate*sec)):
        t=i/rate;f0=120+50*math.sin(2.1*t)+20*math.sin(9*t);ph+=f0/rate;pulse=0
        if ph>=1: ph-=1;pulse=1
        voiced=math.sin(5*t)>-0.4
        x=pulse*9 if voiced else r.gauss(0,.35)
        y=0
        for k,(f,bw) in enumerate([(500+250*math.sin(3*t),80),(1500+500*math.sin(2*t+1),120),(2600,160),(5200,400)]):
            if f>rate*.45: continue
            q=math.exp(-math.pi*bw/rate);v=x*(1-q)*2+2*q*math.cos(2*math.pi*f/rate)*st[k][0]-q*q*st[k][1];st[k]=[v,st[k][0]];y+=v
        e=.5+.5*abs(math.sin(4*t))
        if gap and gap[0]<t<gap[1]: e=0
        s=max(-32000,min(32000,int(y*e*9000)))
        for c in range(ch): out.append(int(s*(1 if c==0 else .4+.3*math.sin(t*2))))
    return out

def fnv(b):
    h = 0xcbf29ce484222325
    for x in b:
        h = (h ^ x) * 0x100000001b3 & (1 << 64) - 1
    return h


source, here = os.path.abspath(sys.argv[1]), os.path.dirname(os.path.abspath(__file__))
os.makedirs(here + "/opus", exist_ok=True)
with tempfile.TemporaryDirectory() as d:
    os.chdir(d)
    open("ref.c", "w").write(REF)
    subprocess.run(["clang", "-O2", f"-I{source}/include", "ref.c", f"{source}/.libs/libopus.a", "-lm", "-o", "ref"], check=True)
    # name, input rate, channels, bit rate, bandwidth, frame ms, mode, in-band FEC
    for name, *a in [("nb10", 16000, 1, 9000, 1101, 10, 1000, 0), ("mb60fec", 16000, 1, 16000, 1102, 60, 1000, 1), ("wb20", 16000, 1, 16000, 1103, 20, 1000, 0),
                     ("wb40stereo", 16000, 2, 24000, 1103, 40, 1000, 1), ("fb20hybrid", 48000, 2, 32000, 1105, 20, 1001, 0)]:
        open("in.s16", "wb").write(speech(a[0], 2, a[1]).tobytes())
        subprocess.run(["./ref", "enc", "in.s16", "packets", *map(str, a), "0"], check=True)
        subprocess.run(["./ref", "dec", "packets", "out.s16"], check=True)
        open(f"{here}/opus/{name}.opus", "wb").write(ogg(unpack(open("packets", "rb").read()), a[1], 312, 300, b"fixture"))
        out = open("out.s16", "rb").read()
        print(f'    ("{name}", {len(out) // 2}, 0x{fnv(out):016X}),')
