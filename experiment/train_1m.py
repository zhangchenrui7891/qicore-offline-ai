"""Train a tiny causal attention language model on original Chinese dialogue/creative examples."""
import base64
import json
from pathlib import Path
import numpy as np
rng=np.random.default_rng(707)
# Each token is a word or short phrase. The model predicts its next token.
themes={
 'flight':(['清晨','黄昏','雨后'],['跑道','机库','山谷'],['航灯','风向袋','机翼'],['飞行员','领航员','学员'],['地图','航线','地平线']),
 'space':(['深夜','黎明','片刻后'],['舷窗','月面','轨道'],['星光','信标','蓝光'],['宇航员','观测员','探险家'],['星图','坐标','地球']),
 'code':(['傍晚','午后','清晨'],['机房','书桌','教室'],['光标','屏幕','指示灯'],['小林','同桌','程序员'],['草稿','代码','笔记']),
 'nature':(['雨后','清晨','黄昏'],['山谷','湖边','林间'],['萤火','月光','露珠'],['向导','旅人','小鹿'],['小路','溪流','远山'])}
lines=[]
def put(k,items): lines.append(([k]+items.split('|')+['<end>']))
for topic,(times,places,objects,people,items) in themes.items():
 for i in range(96):
  t,p,o,h,it=[rng.choice(a) for a in (times,places,objects,people,items)]
  put('story_'+topic,f'{t}|，|{h}|来到了|{p}|。|一旁的|{o}|映在|{it}|旁边|。')
  put('story_'+topic,f'{t}|的|{p}|格外|安静|。|{h}|停下脚步|，|看见了|{o}|。')
  put('next_'+topic,f'过了一会儿|，|{h}|又看了看|{it}|。|远处的|{o}|亮了起来|。')
  put('next_'+topic,f'{h}|轻声说|：|“|看|，|那是|{o}|。|”|大家|朝着|{p}|走去|。')
  put('poem_'+topic,f'{p}|的|{o}|，|轻轻|照亮|{it}|。|\n|{t}|的|风|，|把|远方|带到|眼前|。')
  put('poem_'+topic,f'在|{t}|，|我|望向|{p}|。|\n|一束|光|，|轻轻|落在|{it}|上|。')
dialogues={
 'hello':['你好|！|今天|想|聊点|什么|？','你好|！|我们|可以|写|一段|小故事|，|也可以|一起|算题|。'],
 'intro':['我|是|栖核|，|一个|在|本机|运行|的|小型|对话|模型|。','我是|栖核|。|你|可以|给我|一条|材料|，|然后|追问|。'],
 'thanks':['不客气|！|还想|试试|什么|？','很高兴|能|帮到|你|。'],
 'array':['数组|把|同一类型|的|数据|按顺序|放在|一起|。|在|C++|中|，|第一个|元素|的|下标|是|0|。','把|数组|想成|一排|有编号的|格子|。|下标|从|0|开始|。'],
 'loop':['循环|可以|重复|执行|一段|代码|。|例如|，|用|for|循环|依次|访问|数组|元素|。','先|设置|初值|，|再|判断|条件|。|条件|成立时|执行|循环体|，|然后|更新|计数器|。'],
 'cnn':['卷积核|沿着|输入|移动|，|提取|局部|特征|。|文本|中|相邻|词语|的|组合|就|可以|成为|一种|特征|。'],
 'infer':['推理|把|已有|条件|和|规则|联系起来|，|得到|可以|检查|的|结论|。','先|找出|已知|条件|，|再|检查|规则|是否|适用|。'],
 'example':['例如|，|声明| int a[3] = {5, 8, 2}; |后|，|a[0]|等于|5|，|a[1]|等于|8|。'],
 'loopex':['例如|，| for (int i = 0; i < 3; i++) |会|依次|令|i|取|0、1、2|。'],
 'unknown':['这个|问题|超出|了|内置|小模型|的|训练|范围|。|你|可以|补充|材料|，|然后|在|记忆|中|检索|。']}
for k,ss in dialogues.items():
 for s in ss:
  for i in range(50):put(k,s)
vocab=['<pad>']+sorted(set(w for line in lines for w in line))
ids={s:i for i,s in enumerate(vocab)};D=32;T=36;V=len(vocab)
data=np.zeros((len(lines),T+1),dtype=int)
for i,line in enumerate(lines):data[i,:len(line)]=[ids[w] for w in line]
# Freeze the original 32-wide experiment's split, regardless of model width.
import copy
split_rng=copy.deepcopy(rng)
split_rng.normal(0,.1,size=25040-V)
D=323
def init(a,b):return rng.normal(0,.035,(a,b)).astype('float32')
emb=init(V,D);pos=init(T,D);Q=init(D,D);K=init(D,D);U=init(D,D);O=init(D,D);H=init(D,V);bias=np.zeros(V,dtype='f')
conv=init(3,D); up=init(D,2*D); down=init(2*D,D)
params=[emb,pos,Q,K,U,O,H,bias,conv,up,down];ms=[np.zeros_like(x) for x in params];vs=[x.copy() for x in ms]
# Evaluate on distinct creative sequences held out before gradient updates.
unique=sorted({tuple(row) for row in data if vocab[row[0]].startswith(('next_','poem_','story_'))})
held={unique[i] for i in split_rng.choice(len(unique),size=128,replace=False)}
validation=np.array(sorted(held))
data=np.array([row for row in data if tuple(row) not in held])
def evaluate():
 total=0.;count=0
 for start in range(0,len(validation),16):
  batch=validation[start:start+16];x=batch[:,:-1];y=batch[:,1:];n=x.shape[1]
  raw=emb[x]+pos[:n];z=raw.copy()
  for lag in range(3):z[:,lag:]+=raw[:,:n-lag]*conv[lag]
  q,k,u=[z@w for w in (Q,K,U)]
  scores=(q@k.transpose(0,2,1))/D**.5
  scores[:,np.triu(np.ones((n,n),bool),1)]=-1e6
  a=np.exp(scores-scores.max(2,keepdims=True));a/=a.sum(2,keepdims=True)
  r=z+(a@u)@O;l=np.tanh(r+np.tanh(r@up)@down)@H+bias
  l-=l.max(2,keepdims=True)
  losses=np.log(np.exp(l).sum(2))-np.take_along_axis(l,y[:,:,None],axis=2)[:,:,0]
  total+=losses[y!=0].sum();count+=np.count_nonzero(y)
 return float(total/count)
before=evaluate()
for step in range(1,1561):
 ix=data[rng.integers(len(data),size=28)]; n=np.count_nonzero(ix,axis=1).max()-1
 x=ix[:,:n];y=ix[:,1:n+1];z=emb[x]+pos[:n]
 raw=z
 z=raw.copy()
 for lag in range(3):z[:,lag:]+=raw[:,:n-lag]*conv[lag]
 q,k,u=[z@a for a in (Q,K,U)]
 scores=(q@k.transpose(0,2,1))/D**.5
 scores[:,np.triu(np.ones((n,n),bool),1)]=-1e6
 a=np.exp(scores-scores.max(2,keepdims=True));a/=a.sum(2,keepdims=True)
 c=a@u;res=z+c@O; ff=np.tanh(res@up); h=np.tanh(res+ff@down);l=h@H+bias;p=np.exp(l-l.max(2,keepdims=True));p/=p.sum(2,keepdims=True)
 loss=-np.log(np.maximum(p[np.arange(len(x))[:,None],np.arange(n),y],1e-20))[y!=0].mean()
 p[np.arange(len(x))[:,None],np.arange(n),y]-=1;p*=(y!=0)[:,:,None]/(y!=0).sum()
 def grad(a,b):return a.reshape(-1,a.shape[-1]).T@b.reshape(-1,b.shape[-1])
 dh=(p@H.T)*(1-h*h);dff=(dh@down.T)*(1-ff*ff); dr=dh+dff@up.T; dc=dr@O.T
 da=dc@u.transpose(0,2,1);du=a.transpose(0,2,1)@dc
 ds=a*(da-(da*a).sum(2,keepdims=True))/D**.5
 dq=ds@k;dk=ds.transpose(0,2,1)@q
 dz=dr+dq@Q.T+dk@K.T+du@U.T
 dconv=np.zeros_like(conv); draw=dz.copy()
 for lag in range(3):
  dconv[lag]=(dz[:,lag:]*raw[:,:n-lag]).sum((0,1))
  draw[:,:n-lag]+=dz[:,lag:]*conv[lag]
 de=np.zeros_like(emb);np.add.at(de,x,draw);dp=np.zeros_like(pos);dp[:n]=draw.sum(0)
 gg=[de,dp,grad(z,dq),grad(z,dk),grad(z,du),grad(c,dr),grad(h,p),p.sum((0,1)),dconv,grad(res,dff),grad(ff,dh)]
 for w,m,v,g in zip(params,ms,vs,gg):
  m*=.9;m+=.1*g;v*=.999;v+=.001*g*g
  w-=.001*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
def pack(x):return base64.b64encode(x.astype('<f4').tobytes()).decode()
out=dict(vocab=vocab,D=D,T=T,parameters=sum(x.size for x in params),weights=list(map(pack,params)))
Path(__file__).with_name('chat.json').write_text(json.dumps(out,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
print('learned parameters',out['parameters'],'last minibatch loss',round(float(loss),3))

after=evaluate()
report=dict(seed=707,steps=step,parameters=out['parameters'],heldout_sequences=len(validation),initial_nll=before,final_nll=after)
print(report)
Path('metrics.json').write_text(json.dumps(report,indent=2))
assert np.isfinite(after) and after<before
