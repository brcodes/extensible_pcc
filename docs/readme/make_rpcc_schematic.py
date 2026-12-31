"""Draw rpcc_schematic.svg. Usage: python make_rpcc_schematic.py OUTPUT_STEM"""
import sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon
plt.rcParams.update({'svg.fonttype':'path','font.family':'DejaVu Sans','mathtext.fontset':'stix','svg.hashsalt':'rpcc'})
INK='#1f2937';BLUE='#2563eb';RED='#d9480f';PUR='#7c3aed';GREY='#6b7280'
fig=plt.figure(figsize=(16,12.6));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,16);ax.set_ylim(0.2,12.8);ax.axis('off')
fig.patch.set_facecolor('white')
def band(y0,y1,c,t,s):
    ax.add_patch(FancyBboxPatch((.25,y0),15.5,y1-y0,boxstyle='round,pad=0,rounding_size=.2',fc=c,ec='none',zorder=0))
    ax.text(.5,y1-.33,t,fontsize=15,weight='bold',color=INK,va='center');ax.text(.5,y1-.7,s,fontsize=12.5,color=GREY,va='center')
band(10.45,12.55,'#f5f0ff','Label','training only')
band(8.45,10.3,'#eef4ff','Layer 2: words','12 units')
band(4.0,5.9,'#eef4ff','Layer 1: hidden','10 units')
band(.5,2.05,'#f3f4f6','Input','21 acoustic channels')
def box(x,y,t,c=INK,a=1,fc='white',w=1.15,h=.95):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0,rounding_size=.12',fc=fc,ec=c,lw=3,alpha=a,zorder=4));ax.text(x,y,t,fontsize=25,ha='center',va='center',color=c,alpha=a,zorder=5)
def err(x,y,t,c,dx=0,dy=0,**k):
    ax.add_patch(Circle((x,y),.38,fc='white',ec=c,lw=3,zorder=4));ax.text(x,y,t,fontsize=21,ha='center',va='center',color=c,zorder=5)
def W(x,y,t,c,flip=1):
    w,h,s=.42,.33,.13*flip
    ax.add_patch(Polygon([(x-w-s,y-h),(x+w-s,y-h),(x+w+s,y+h),(x-w+s,y+h)],fc='white',ec=c,lw=2.4,zorder=4));ax.text(x,y,t,fontsize=17,ha='center',va='center',color=c,zorder=5)
def path(p,c,ls='-',a=1,lw=2.6,head=True):
    for i in range(len(p)-1):
        last=i==len(p)-2
        if last and head: ax.annotate('',xy=p[-1],xytext=p[-2],arrowprops=dict(arrowstyle='-|>,head_length=.7,head_width=.32',color=c,lw=lw,ls=ls,alpha=a,shrinkA=0,shrinkB=0,mutation_scale=17),zorder=2)
        else: ax.plot(*zip(p[i],p[i+1]),color=c,lw=lw,ls=ls,alpha=a,zorder=2,solid_capstyle='round')
def sg(x,y,t,c): ax.text(x,y,t,fontsize=19,weight='bold',color=c,ha='center',va='center',zorder=6)
def chip(x,y,t):
    ax.text(x,y,t,fontsize=13.5,color=PUR,ha='left',va='center',zorder=6,bbox=dict(boxstyle='round,pad=.35',fc='white',ec=PUR,lw=1.5,ls='--'))
L2,L1,L0,LC=9.15,4.7,1.2,11.35
XB,XE,XH=5.4,8.0,10.6
for y,i in((L2,2),(L1,1)):
    box(2.15,y,rf'$\hat{{r}}_{i}$',a=.45); W(3.75,y,rf'$V_{i}$',RED)
    path([(2.73,y),(3.25,y)],RED); path([(4.25,y),(XB-.58,y)],RED)
    box(XB,y,rf'$\bar{{r}}_{i}$',RED); box(XH,y,rf'$\hat{{r}}_{i}$')
    path([(XB+.58,y),(XH-.58,y)],INK)
    path([(XH+.58,y),(12.15,y)],RED,a=.5); ax.text(12.3,y,r'to $t{+}1$',fontsize=14,color=RED,va='center',alpha=.85)
# input error
box(XB,L0,r'$I_t$'); e0=2.95
path([(XB+.58,L0),(XE,L0),(XE,e0-.38)],BLUE); sg(XE+.25,e0-.62,'+',BLUE)
path([(XB,L1-.48),(XB,e0),(XE-.38,e0)],BLUE); W(6.5,e0,r'$U_1$',BLUE); sg(XE-.6,e0+.27,'−',BLUE)
err(XE,e0,r'$e_0$',BLUE)
path([(XE+.38,e0),(XH,e0),(XH,L1-.48)],BLUE); W(9.5,e0,r'$U_1^{\sf T}$',BLUE,-1); sg(XH+.27,L1-.75,'+',BLUE)
chip(8.95,2.33,r'trains $U_1$'); path([(XE+.28,e0-.27),(XE+.55,2.33),(8.85,2.33)],PUR,'--',head=False)
# layer error
e1=7.35
path([(XB-.2,L1+.48),(XB-.2,e1-.17),(XE-.34,e1-.17)],BLUE); sg(XE-.6,e1-.42,'+',BLUE)
path([(XB+.2,L2-.48),(XB+.2,e1+.17),(XE-.34,e1+.17)],BLUE); W(6.6,e1+.3,r'$U_2$',BLUE); sg(XE-.6,e1+.42,'−',BLUE)
err(XE,e1,r'$e_1$',BLUE)
path([(XE+.34,e1+.17),(XH,e1+.17),(XH,L2-.48)],BLUE); W(9.4,e1+.3,r'$U_2^{\sf T}$',BLUE,-1); sg(XH+.27,L2-.75,'+',BLUE)
path([(XE+.34,e1-.17),(XH+.3,e1-.17),(XH+.3,L1+.48)],BLUE); sg(XH+.57,L1+.78,'−',BLUE)
# within-layer error
ep=5.98
path([(6.75,L1),(6.75,ep),(XE-.38,ep)],RED); sg(XE-.6,ep+.25,'−',RED)
path([(XH-.3,L1+.48),(XH-.3,ep),(XE+.38,ep)],RED); sg(XE+.6,ep+.25,'+',RED)
err(XE,ep,r"$e_1^{\,\prime}$",RED)
ax.plot([XE,XE],[ep-.38,L1+.42],color=PUR,lw=2.2,ls='--',zorder=2)
ax.text(XE,L1+.34,r'trains $V_1$',fontsize=13.5,color=PUR,ha='center',va='center',zorder=6,bbox=dict(boxstyle='round,pad=.3',fc='white',ec=PUR,lw=1.5,ls='--'))
# class
path([(XB,L2+.48),(XB,LC),(XE-.38,LC)],PUR,'--'); ax.text(6.6,LC,'softmax',fontsize=13.5,color=PUR,ha='center',va='center',zorder=6,bbox=dict(boxstyle='round,pad=.35',fc='white',ec=PUR,lw=1.8)); sg(XE-.6,LC+.27,'−',PUR)
ax.text(XE,12.32,r'$y$',fontsize=23,color=PUR,ha='center',va='center'); path([(XE,12.12),(XE,LC+.38)],PUR,'--'); sg(XE+.25,LC+.6,'+',PUR)
err(XE,LC,r'$e_{y}$',PUR); path([(XE+.38,LC),(XH-.58,LC)],PUR,'--')
box(XH,LC,r'$\hat{r}_c$',PUR); path([(XH,L2+.48),(XH,LC-.48)],PUR,'--')
path([(XH+.58,LC),(11.85,LC)],PUR,'--',head=False); chip(12.0,LC,r"trains $U_2$ and $V_2$")
# decision
path([(XH+.58,L2-.28),(12.0,L2-.28),(12.0,7.9),(12.45,7.9)],INK)
ax.text(12.6,7.9,'softmax, then\npick the word',fontsize=14,color=INK,va='center',weight='bold',linespacing=1.3)
# time labels
for x,t,c in((2.15,r'time $t{-}1$',GREY),((XB+XH)/2,r'time $t$',INK)): ax.text(x,.78 if c==GREY else .78,'',fontsize=1)
ax.text(2.15,L2-.95,r'time $t{-}1$',fontsize=14,color=GREY,ha='center'); ax.text(2.15,L1-.95,r'time $t{-}1$',fontsize=14,color=GREY,ha='center')
ax.text(XB-.75,L1-.98,'predicted',fontsize=14,color=RED,ha='right',va='center'); ax.text(XB-.75,L2-.98,'predicted',fontsize=14,color=RED,ha='right',va='center')
ax.text(XH+.72,L1-.48,'corrected',fontsize=14,color=INK,va='center'); ax.text(XH+.72,L2+.5,'corrected',fontsize=14,color=INK,va='center')
# legend
x=12.75
for y,c,ls,t in((6.75,BLUE,'-','between-layer error'),(6.35,RED,'-','recurrence in time'),(3.55,PUR,'--','training only')): pass
ly=1.28
for x0,c,ls,t in((8.9,BLUE,'-','between layers'),(11.35,RED,'-','across time'),(13.5,PUR,'--','training only')):
    ax.plot([x0,x0+.55],[ly,ly],color=c,lw=3.2,ls=ls); ax.text(x0+.7,ly,t,fontsize=13.5,color=INK,va='center')
fig.savefig(sys.argv[1]+'.svg',metadata={'Date':None}); fig.savefig(sys.argv[1]+'.png',dpi=90)
