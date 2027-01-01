#include <metal_stdlib>
using namespace metal;

constant uint W=BEAM_SLOTS, F=CHILDREN, H=32, V=12, A=64;
constant uint FIRST_B=1536, OPT=1568, OUT=7744, OUT_B=8160, VALUE=8173, NORMALIZE=8185;
struct Meta {
    uint start, count, legal, initial, protect, budget, stars, depth, width, policy, margin, scope, original, neural;
    uint finalists, through;
    float priorWeight, reorderCost, earlyMargin;
    uint fanout;
    uint archive, revealCount, explore;
};
struct Edge {
    float linear[32];
    float dead, attack_hp, enemy_hp, result;
};
struct Beam {
    uint valid, closed, n, done, setup, pending, route, key;
    int stars, budget;
    float strength, prior;
    uint steps[10];
    float bias[32];
    float cumulative[10];
};
struct Pick {
    uint parent, index, key, done, setup;
    float prior, strength;
    uint signature;
};
constant uint PASS=0xffffffff;

kernel void embed(device const float *x [[buffer(0)]],device const float *weights [[buffer(1)]],
                  device Edge *edges [[buffer(2)]],uint idx [[thread_position_in_grid]]){
    uint i=idx/H, h=idx%H;
    device const float *r=x+A*i;
    float t=weights[FIRST_B+h]+weights[OPT+uint(r[51])*H+h];
    for(uint k=0;k<48;++k) t=fma(r[k],weights[h*48+k],t);
    edges[i].linear[h]=t;
    if(h==0){edges[i].dead=0;edges[i].attack_hp=0;edges[i].enemy_hp=0;edges[i].result=0;}
}

// The frozen long1 two-unit combat network. Each group handles one observed pair.
kernel void battle(device const float *pairs [[buffer(0)]],device const float *w [[buffer(1)]],
                   device Edge *edges [[buffer(2)]],uint i [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_threadgroup]]){
    threadgroup float a[192],b[192];
    device const float *r=pairs+184*i;
    a[lane]=lane<183?r[lane]:0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off=8197;
    for(uint l=0;l<4;l++){
        uint ni=l==0?183:(l==3?128:192),no=l<2?192:(l==2?128:6);
        if(lane<no){
            float t=w[off+ni*no+lane];
            for(uint j=0;j<ni;j++)t=fma(a[j],w[off+lane*ni+j],t);
            b[lane]=l<3?t/(1.f+exp(-t)):t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a[lane]=b[lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        off+=no*(ni+1);
    }
    if(lane==0){
        uint e=uint(r[183]),choice=0;
        for(uint k=1;k<4;k++)if(a[k]>a[choice])choice=k;
        edges[e].result=float(choice);
        edges[e].dead=choice>=2?1.f:0.f;
        edges[e].attack_hp=choice==1?0.f:clamp(r[86]/3.f+a[4],0.f,1.f);
        edges[e].enemy_hp=choice>=2?0.f:clamp(r[175]/3.f+a[5],0.f,1.f);
    }
}

uint priority(uint achieved,uint held,uint setup,int stars,int reserve,uint funded){
    uint order=(reverse_bits(achieved)>>25);
    uint strategic=(popcount(achieved & held)*8+popcount(achieved))*1024+order;
    uint progress=popcount(setup & ~achieved)*1024+min(funded,7u)*128+uint(clamp(stars,0,min(127,max(reserve,0))));
    return (strategic<<14)+progress;
}

bool allowed(device const float *x,device const Edge *edges,thread const Beam &p,
             device const float *r,uint id){
    uint kind=uint(r[48]),src=uint(r[49]),dst=uint(r[50]),opt=uint(r[51]);
    if(p.pending<121) return kind==9 && dst==p.pending;
    if(kind==9 && p.n>0)return false;
    if(kind==10)return true;
    if(int(round(r[23]*10.f))>p.stars)return false;
    bool arrived=r[57]>=121.f, empty=r[58]==0, unlocked=r[56]>=192.f;
    float damage=0;
    for(uint k=0;k<p.n;++k){
        uint t=p.steps[k];
        if(id==t)return false;
        device const float *q=x+A*t;
        uint a=uint(q[48]),s=uint(q[49]),d=uint(q[50]);
        if(a==8 && q[51]==r[56])unlocked=true;
        if(a==2 && d==src && q[49]==r[57])arrived=true;
        if(a==2 && (r[58]==2.f?dst:src)==s)empty=true;
        // A predicted attacker loss or advance frees its source city.
        if(r[58]==3.f && a==1 && s==src && (edges[t].result==1.f || edges[t].result==3.f))empty=true;
        if((a==2 && d==src && kind==5)||(a==5 && s==src && kind==5))return false;
        if(src<121 && s==src && a<=4 && kind<=4)return false;
        if(kind==2 && ((a==2 && dst==d)||(a==5 && dst==s)))return false;
        if(kind==1 && a==1 && d==dst){
            damage+=max(0.f,q[37]-edges[t].enemy_hp);
            if(edges[t].dead>0 || damage>=r[37])return false;
        }
        if(a==1 && edges[t].result==3 && (d==dst || (kind==5 && d==src)))return false;
        if((kind==6||kind==7) && (a==6||a==7) && dst==d)return false;
        if(kind==8 && a==8 && q[51]==r[51])return false;
        if(kind==4 && a==4 && src==s && dst==d)return false;
    }
    return arrived && empty && unlocked;
}

float output_value(device const float *w,device const Edge &e,thread const Beam &p,uint j){
    float t=w[OUT_B+j];
    for(uint h=0;h<H;h++)t=fma(max(0.f,e.linear[h]+p.bias[h]),w[OUT+j*H+h],t);
    return t;
}

// The root uses the engine's original order. Additional rows are private to a witnessed prefix.
uint2 choices(Meta m,device const uint *lists,uint t,uint k){
    if(t==0)return uint2(0,m.legal);
    if(!m.scope)return uint2(0,m.count);
    if(t>lists[m.scope+1])return uint2(0,lists[m.scope]);
    uint at=m.scope+2+2*((t-1)*W+k);
    return uint2(lists[at],lists[at+1]);
}

// A collision affects only the soft repeat cost. All paths remain eligible.
uint token(uint id) {
    uint a=(id+1)*0x9e3779b9u;
    return (a^(a>>16))*0x85ebca6bu;
}

kernel void propose(device const Meta *metas [[buffer(0)]],device const float *x [[buffer(1)]],
     device const float *weights [[buffer(2)]],device const Edge *edges [[buffer(3)]],
     device const Beam *parents [[buffer(4)]],device Pick *children [[buffer(5)]],
     device const uint *level [[buffer(6)]],device const uint *lists [[buffer(7)]],device const uint *options [[buffer(8)]],
     uint g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint t=*level;
    uint board=g/W,k=g%W;
    Meta m=metas[board];
    if(k>=m.width || (t==0 && k>0))return;
    Beam p={};
    if(t==0){
        p.valid=1;p.done=m.initial;p.pending=121;p.stars=int(m.stars);p.budget=int(m.budget);
    }else{p=parents[g];}
    uint offset=board*W*F+k*m.fanout;
    uint limit=t==0?m.finalists:m.fanout;
    uint2 list=choices(m,lists,t,k);
    uint last=list.y;
    uint signature=0;
    if(p.valid && m.reorderCost>0.f && t<m.through){
        for(uint i=0;i<p.n;++i)signature+=token(p.steps[i]);
    }
    if(!p.valid || p.closed){
        if(lane<limit){
            Pick hold={g,PASS,(p.valid && lane==0)?p.key:0u,p.done,p.setup,p.prior,p.strength,signature};
            children[offset+lane]=hold;
        }
        return;
    }
    // A SIMD group ranks one parent.
    uint base=1+priority(p.done,m.protect,p.setup,p.stars,p.budget,p.route);
    uint bestKey=0;
    float firstLogit=0.f;
    uint picked[12];
    for(uint j=0;j<limit;j++){
        uint index=PASS,key=0,gain=0,setup=0;
        float score=-INFINITY;
        for(uint localId=lane;localId<last;localId+=32){
            uint id=m.start+(list.x?lists[list.x+localId]:localId);
            bool used=false;
            for(uint b=0;b<j;b++)used|=(picked[b]==id);
            if(used)continue;
            device const float *r=x+id*A;
            if(t>0 && !list.x){
                if(m.neural&1u){
                    if(!options[W*m.start+k*m.count+localId])continue;
                }else if(!allowed(x+A*m.start,edges+m.start,p,r,id-m.start))continue;
            }
            uint drop=uint(r[53]);
            if(uint(r[48])==1 && edges[id].result==0.f)drop &= ~uint(r[54]);
            uint done=(p.done & ~drop)|uint(r[52]);
            uint advance=p.setup|uint(r[55]);
            int cost=int(round(r[23]*10.f));
            bool tech=r[63]>0.f;
            uint rank=1+priority(done,m.protect,advance,p.stars-cost,p.budget-(tech?cost:0),p.route+uint(tech));
            rank-=uint(r[61])<<21;
            float logit=output_value(weights,edges[id],p,0);
            if(rank>key || (rank==key && logit>score)){
                index=id;key=rank;score=logit;gain=done;setup=advance;
            }
        }
        uint top=simd_max(key);
        float highest=simd_max(key==top?score:-INFINITY);
        uint winner=simd_min(key==top && score==highest?index:PASS);
        if(j==0){bestKey=top;firstLogit=highest;}
        // Preserve the option to serve an available order before spending its unit.
        bool cut=t==0 || !(m.policy&2u);
        float margin=(t>0 && t<m.through)?m.earlyMargin:as_type<float>(m.margin);
        if(j>0 && top<=base && (top<bestKey || (cut && highest<firstLogit-margin)))winner=PASS;
        picked[j]=winner;
        if(winner==PASS){
            if(lane==0){
                for(uint b=j;b<limit;b++){
                    Pick end={g,PASS,j==0 && b==0?p.key:0u,p.done,p.setup,p.prior,p.strength,signature};
                    children[offset+b]=end;
                }
            }
            break;
        }
        if(index==winner){
            float delta=0.f;
            if(x[A*winner+48]!=10.f){
                for(uint f=0;f<V;f++){
                    float y=clamp(output_value(weights,edges[winner],p,f+1),-2.f,2.f);
                    delta+=y*weights[NORMALIZE+f]*weights[VALUE+f];
                }
                if(x[A*winner+48]==1.f){
                    float lost=x[A*winner+34]-edges[winner].attack_hp;
                    float hit=x[A*winner+37]-edges[winner].enemy_hp;
                    delta=0.5f*delta+0.15f*(hit-lost);
                }
            }
            Pick sel={g,winner,key,gain,setup,p.prior+score,p.strength+delta,signature+token(winner-m.start)};
            children[offset+j]=sel;
        }
    }
}

// Save closed reveal prefixes before they compete with longer paths for the same slots.
void save_reveals(Meta m,device const float *x,device const Beam *parents,
                  device const Pick *children,device uint *answers,uint t,uint n,uint lane){
    uint selected[4];
    for(uint j=0;j<m.revealCount;++j){
        uint index=PASS,key=0;
        float best=-INFINITY;
        for(uint i=lane;i<n;i+=32){
            Pick q=children[i];
            if(!q.key || q.index==PASS || q.index>=m.start+m.legal)continue;
            device const float *r=x+A*q.index;
            if(r[48]!=2.f || r[62]==0.f || !(uint(r[52])&m.explore))continue;
            if((q.done&m.protect)!=m.protect)continue;
            bool used=false;
            for(uint k=0;k<j;k++)used|=children[selected[k]].index==q.index;
            if(used)continue;
            if(q.key>key || (q.key==key && q.strength>best)){
                index=i;key=q.key;best=q.strength;
            }
        }
        uint top=simd_max(key);
        if(!top)break;
        float score=simd_max(key==top?best:-INFINITY);
        selected[j]=simd_min(key==top && best==score?index:PASS);
        if(selected[j]!=index)continue;
        Pick q=children[index];
        device uint *out=answers+24*(m.archive+t*m.revealCount+j);
        out[0]=t+1;out[1]=q.done;out[2]=q.key;out[3]=as_type<uint>(q.strength);
        if(t>0){
            device const Beam &p=parents[q.parent];
            for(uint h=0;h<t;h++){
                out[4+h]=p.steps[h];
                out[14+h]=as_type<uint>(p.cumulative[h]);
            }
        }
        out[4+t]=q.index-m.start;
        out[14+t]=as_type<uint>(q.strength);
    }
}

kernel void prune(device const Meta *metas [[buffer(0)]],device const float *x [[buffer(1)]],
     device const float *weights [[buffer(2)]],device const Edge *edges [[buffer(3)]],
     device const Beam *parents [[buffer(4)]],device const Pick *children [[buffer(5)]],
     device const uint *level [[buffer(6)]],device Beam *next [[buffer(7)]],
     device uint *answers [[buffer(8)]],uint b [[threadgroup_position_in_grid]],
     uint lane [[thread_index_in_simdgroup]]){
    uint t=*level;
    Meta m=metas[b];
    uint n=t==0?m.finalists:m.width*m.fanout;
    uint begin=b*W*F;
    if(m.revealCount)save_reveals(m,x,parents,children+begin,answers,t,n,lane);
    uint selected[BEAM_SLOTS];
    uint count=(t==0 || t+1==m.depth)?m.finalists:m.width;
    bool adjust=t>0 && t<m.through && t+1<m.depth;
    uint repeats=0;
    uint covered=0;
    bool diverse=t>0 && t<(m.policy>>2);
    for(uint j=0;j<count;j++){
        uint ix=PASS, key=0;
        float best=-INFINITY, tie=-INFINITY;
        for(uint a=lane;a<n;a+=32){
            bool used=false;
            for(uint h=0;h<j;h++)used|=selected[h]==a;
            Pick q=children[begin+a];
            if(used || q.key==0)continue;
            float v=(m.policy&1u)?q.prior:q.strength;
            if(adjust){
                v+=m.priorWeight*q.prior;
                if((repeats & (1u<<(a/32)))!=0)v-=m.reorderCost;
            }
            // Keep distinct parents before taking siblings at equal goal priority.
            uint rank=diverse?2*q.key+uint((covered&(1u<<(a/m.fanout)))==0):q.key;
            if(rank>key || (rank==key && (v>best || (v==best && q.prior>tie)))){
                ix=a;key=rank;best=v;tie=q.prior;
            }
        }
        uint mx=simd_max(key);
        float v=simd_max(key==mx?best:-INFINITY);
        float u=simd_max(key==mx && best==v?tie:-INFINITY);
        selected[j]=simd_min(key==mx && best==v && tie==u?ix:PASS);
        if(diverse && selected[j]!=PASS)covered|=1u<<(selected[j]/m.fanout);
        if(adjust && m.reorderCost>0.f && selected[j]!=PASS){
            Pick chosen=children[begin+selected[j]];
            for(uint a=lane;a<n;a+=32){
                Pick q=children[begin+a];
                if(q.key==chosen.key && q.signature==chosen.signature)repeats|=1u<<(a/32);
            }
        }
    }
    if(lane>=m.width)return;
    uint slot=b*W+lane;
    if(lane>=count || selected[lane]==PASS){next[slot].valid=0;return;}
    Pick q=children[begin+selected[lane]];
    Beam p={};
    if(t>0) p=parents[q.parent];
    else {p.stars=int(m.stars);p.budget=int(m.budget);p.pending=121;}
    p.valid=1;
    p.key=q.key;p.done=q.done;p.setup=q.setup;p.prior=q.prior;p.strength=q.strength;
    if(q.index==PASS)p.closed=1;
    else {
        device const float *r=x+A*q.index;
        uint kind=uint(r[48]);
        p.cumulative[p.n]=q.strength;
        // Row buffers can move between layers. Beam paths use board-local indices.
        p.steps[p.n++]=q.index-m.start;
        p.closed=uint(kind==10 || r[62]>0.f || (t==0 && kind==9));
        if(kind==9)p.pending=121;
        if((kind==6||kind==7) && r[59]<121){
            int pop=0;
            for(uint h=0;h<p.n;h++){
                device const float *prev=x+A*(m.start+p.steps[h]);
                if(prev[59]==r[59]){
                    if(prev[48]==9)pop=-100;
                    else pop+=int(round(3.f*prev[24]));
                }
            }
            if(pop>=int(r[60]))p.pending=uint(r[59]);
        }
        int cost=int(round(10.f*r[23]));
        p.stars-=cost;
        if(r[63]>0){p.route++;p.budget-=cost;}
        if(!p.closed){
            float diff[12];
            for(uint f=0;f<V;f++)
                diff[f]=clamp(output_value(weights,edges[q.index],p,f+1),-2.f,2.f)*weights[NORMALIZE+f];
            diff[0]=-float(cost)/20.f;
            for(uint h=0;h<H;h++){
                for(uint f=0;f<V;f++)p.bias[h]=fma(diff[f],weights[h*48+11+f],p.bias[h]);
            }
        }
    }
    next[slot]=p;
    if(t+1==m.depth){
        device uint *out=answers+24*slot;
        out[0]=p.n;out[1]=p.done;out[2]=p.key;out[3]=as_type<uint>(p.strength);
        for(uint j=0;j<p.n;j++){
            out[4+j]=p.steps[j];
            out[14+j]=as_type<uint>(p.cumulative[j]);
        }
    }
}

// Offline only. Record the post-prune paths and the last stage reached by each action.
// Neither these records nor any engine path are inputs to the search.
kernel void trace_layer(device const Meta *metas [[buffer(0)]],device const float *x [[buffer(1)]],
    device const Edge *edges [[buffer(2)]],device const Beam *parents [[buffer(3)]],
    device const Pick *children [[buffer(4)]],device const uint *level [[buffer(5)]],
    device const Beam *next [[buffer(6)]],device uint *log [[buffer(7)]],
    device const uint *lists [[buffer(8)]],device const uint *options [[buffer(9)]],
    uint b [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint t=*level;
    Meta m=metas[b];
    uint stride=m.count+11;
    device uint *out=log+W*(m.depth*(m.start+11*b)+t*stride);
    if(lane<m.width){
        device const Beam &p=next[b*W+lane];
        if(p.valid){
            out[lane*stride]=p.n;
            for(uint j=0;j<p.n;j++)out[lane*stride+1+j]=p.steps[j];
        }
    }
    uint limit=t==0?m.finalists:m.fanout;
    for(uint k=0;k<(t==0?1u:m.width);k++){
        uint slot=b*W+k;
        Beam p={};
        if(t>0)p=parents[slot];
        if(t>0 && !p.valid)continue;
        device const Pick *picks=children+b*W*F+k*m.fanout;
        uint2 list=choices(m,lists,t,k);
        for(uint i=lane;i<m.count;i+=32) {
            uint id=m.start+i;
            device const float *r=x+A*id;
            uint stage=0;
            bool present=i<list.y;
            if(list.x){
                present=false;
                for(uint j=0;j<list.y;j++)present|=lists[list.x+j]==i;
            }
            if(p.closed)stage=2;
            else if(!present)stage=(t==0?1u:0u);
            else if(t>0 && !list.x && (m.neural&1u) && !options[W*m.start+k*m.count+i])stage=9;
            else if(t>0 && !list.x && !(m.neural&1u) && !allowed(x+A*m.start,edges+m.start,p,r,i)){
                if(p.pending<121 || uint(r[48])==9)stage=3;
                else if(int(round(r[23]*10.f))>p.stars)stage=4;
                else stage=5;
            }else{
                stage=picks[limit-1].index==PASS?6:7;
                for(uint j=0;j<limit;j++)if(picks[j].index==id)stage=8;
            }
            out[k*stride+11+i]=stage;
        }
    }
}
