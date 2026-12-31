// Bits are observable relationships between one action slot and the predicted prefix.
// The same kernel emits the teacher's input features and evaluates the live model.
struct Predicted {
    uint pending, kills;
    bool metropolis, stop;
};

Predicted summarize(device const float *x,device const Edge *edges,thread const Beam &p,
                    device const uint *facts){
    Predicted v={121,0,false,false};
    for(uint k=0;k<p.n;k++){
        uint i=p.steps[k],f=facts[i];
        device const float *r=x+A*i;
        uint a=uint(r[48]);
        v.stop|=a==3 && (f&128)!=0;
        v.kills+=uint(a==1 && edges[i].dead>0);
        if((a==6||a==7||a==9) && r[59]<121){
            int points=0,level=int(f>>24),threshold=int(r[60]);
            for(uint j=0;j<=k;j++){
                uint id=p.steps[j];
                device const float *q=x+A*id;
                if(q[59]!=r[59])continue;
                int multiplier=max(1,int((facts[id]>>16)&255));
                if(q[48]==9)threshold+=(++level)+1;
                points+=int(round(3.f*q[24]))*multiplier;
            }
            v.pending=points>=threshold?uint(r[59]):121;
            v.metropolis|=level>=5 || (level==4 && v.pending<121);
        }
    }
    return v;
}

uint relation(device const float *x,device const Edge *edges,thread const Beam &p,
              Meta m,uint j,device const uint *facts,Predicted v){
    device const float *r=x+A*j;
    uint kind=uint(r[48]),src=uint(r[49]),dst=uint(r[50]);
    bool advanced=(m.neural&2u)!=0;
    uint flags=advanced?facts[m.start+j]:0;
    uint place=kind==5?src:dst;
    bool locked=r[56]<192.f,waiting=r[57]<121.f;
    bool blocked=r[58]!=0.f, taken=false, freed=false, used=false, spent=false;
    bool killed=false, developed=false, captured=false, attacked=false, hit=false;
    bool researched=false, rewarded=false, lost=false, landed=false;
    bool escaped=false,promotion=false,duplicate=false;
    float damage=0.f;
    int capacity=kind==5?int(r[60]):0;
    for(uint k=0;k<p.n;k++){
        uint i=p.steps[k];
        device const float *q=x+A*i;
        uint a=uint(q[48]),s=uint(q[49]),d=uint(q[50]);
        uint outcome=uint(edges[i].result);
        if(advanced){
            uint f=facts[m.start+i];
            if(kind==7 && a==7 && q[51]==r[51]){
                duplicate|=(flags&1)!=0 || ((flags&2)!=0 && q[59]==r[59]);
            }
            if(a==1 && outcome!=1 && (outcome==3?d:s)==src){
                escaped=(f&16)!=0;
                promotion|=(f&32)!=0 && outcome>=2;
            }
            if(a==2 && d==src && kind==1){
                uint distance=max(uint(abs(int(src%11)-int(dst%11))),uint(abs(int(src/11)-int(dst/11))));
                if((f&15)>=distance)waiting=false;
            }
        }
        bool vacates=a==2 || (a==1 && (outcome==1 || outcome==3));
        bool lands=a==2 || (a==1 && outcome==3);
        used|=i==j;
        if(a==8){
            if(q[51]==r[56])locked=false;
            researched|=q[51]==r[51];
        }
        if(a==9){
            rewarded|=d==dst;
            if(d==src)capacity--;
        }
        captured|=a==3;
        if(a==1 && outcome==1 && q[60]==r[49]){capacity--;lost=true;}
        if(a==5 && s==src)capacity++;
        if(src<121 && s==src && a<=4){
            spent=true;
            attacked|=a==1;
        }
        if(lands && d==src){
            landed=true;
            if(a==2 && q[49]==r[57])waiting=false;
        }
        if(a==1 && d==dst){
            damage+=max(0.f,q[37]-edges[i].enemy_hp);
            hit=true;
            killed|=edges[i].dead>0 || damage>=r[37];
        }
        developed|=(a==6||a==7) && d==dst;
        if(place<121){
            if((vacates && s==place)||(a==1 && outcome==2 && d==place)){
                blocked=false;freed=true;taken=false;
            }
            if((lands && d==place)||(a==5 && s==place))taken=true;
        }
    }
    if(advanced){
        if(kind==2){
            if(escaped){spent=false;attacked=false;}
            else if((flags&64)!=0)waiting=true;
        }
        if(kind==4 && (flags&64)!=0){
            waiting=!promotion;
            if(promotion)spent=false;
        }
        if(kind==7){
            locked|=((flags>>8)&15)>v.kills || ((flags&4)!=0 && !v.metropolis);
            used|=duplicate;
        }
        if(kind==9 && (flags&64)!=0){
            waiting=!rewarded;
            rewarded=false;
        }
        locked|=v.stop;
    }
    bool footprint=kind==2 && (flags&1024)!=0;
    return kind | (uint(j<m.legal)<<4) | (uint(j>=m.original)<<5)
        | (uint(int(round(r[23]*10.f))>p.stars)<<6) | (uint(locked)<<7)
        | (uint(v.pending<121)<<8) | (uint(dst<121 && dst==v.pending)<<9)
        | (uint(waiting)<<10) | (uint(capacity>0)<<11)
        | (uint(used)<<12) | (uint(spent)<<13) | (uint(taken)<<14) | (uint(blocked)<<15)
        | (uint(killed)<<16) | (uint(developed)<<17) | (uint(researched)<<18)
        | (uint(kind==9 && rewarded)<<19) | (uint(attacked)<<20)
        | (uint(hit)<<21) | (uint(landed)<<22) | (uint(freed)<<23)
        | (uint(footprint?escaped:r[56]<192.f)<<24) | (uint(footprint?v.kills>0:r[57]<121.f)<<25)
        | (uint(captured)<<26) | (uint(r[23]>0.f)<<27)
        | (uint(r[58]!=0.f)<<28) | (uint(advanced?v.stop:lost)<<29)
        | (uint(footprint?(flags&256)!=0:r[47]>0.f)<<30) | (uint(footprint?(flags&512)!=0:kind==5 && r[60]>0.f)<<31);
}

// Four lookups map a 32-bit word to the first affine layer of the 44→16→1 network.
float proposal_logit(device const float4 *weights,uint bits){
    float score=weights[4100].x;
    for(uint i=0;i<4;i++){
        float4 v=weights[4*(bits&255)+i]+weights[1024+4*((bits>>8)&255)+i]
            +weights[2048+4*((bits>>16)&255)+i]+weights[3072+4*(bits>>24)+i];
        score+=dot(max(v,0.f),weights[4096+i]);
    }
    return score;
}

kernel void generate_options(device const Meta *metas [[buffer(0)]],device const float *rows [[buffer(1)]],
    device const Edge *edges [[buffer(2)]],device const Beam *parents [[buffer(3)]],
    device const float4 *weights [[buffer(4)]],device uint *output [[buffer(5)]],
    device const uint *facts [[buffer(6)]],
    uint g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    Meta m=metas[g/W];
    uint k=g%W;
    if(k>=m.width)return;
    Beam p=parents[g];
    if(!p.valid || p.closed)return;
    Predicted v={p.pending,0,false,false};
    if(m.neural&2u)v=summarize(rows+m.start*A,edges+m.start,p,facts+m.start);
    for(uint i=lane;i<m.count;i+=32){
        uint word=relation(rows+m.start*A,edges+m.start,p,m,i,facts,v);
        output[W*m.start+k*m.count+i]=(m.neural&1u)?uint(proposal_logit(weights,word)>=0):word;
    }
}
