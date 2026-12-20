"""Regenerate the five plots from new calculations on a noninteractive backend."""
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def draw(out, curves):
    folder = out / "figures"
    folder.mkdir()
    hh, fixedh, base = curves["sequential"], curves["fixed"], curves["single"]
    left, right = next((a, b) for a, b in zip(hh, hh[1:]) if a[0] <= 4 <= b[0])
    weight = (4-left[0]) / (right[0]-left[0])
    g = (1-weight)*left[1] + weight*right[1]
    mpl.rcParams.update({'font.family':['Liberation Serif', 'DejaVu Serif'],'font.size':11,'mathtext.fontset':'stix','axes.spines.top':False,'axes.spines.right':False,'xtick.color':'#283442','ytick.color':'#283442','axes.labelcolor':'#141f2d','axes.edgecolor':'#536272','axes.linewidth':.7,'xtick.major.size':3,'ytick.major.size':3})
    blue, teal, warm = '#143c61', '#00665f', '#88482b'

    # Unit-stake phase diagram.
    fig,ax=plt.subplots(figsize=(6.45,3.16))
    fig.subplots_adjust(left=.092,right=.985,bottom=.196,top=.974)
    x=np.linspace(0,2.5,501)
    y=np.maximum(x,2*x-1)
    ax.fill_between(x,0,y,fc='#eeeef1')
    ax.fill_between(x,y,2*x,fc='#ffe4be')
    ax.fill_between(x,2*x,5,fc='#ceebe6')
    ax.plot(x,2*x,lw=1.5,color=teal)
    ax.plot(x[x<=1],y[x<=1],lw=1.5,color=blue)
    ax.plot(x[x>=1],y[x>=1],lw=1.5,ls='--',color=blue)
    ax.set(xlim=(0,2.5),ylim=(0,5),xlabel='Signal decay exponent  $s$',ylabel='Cost decay exponent  $p$')
    ax.text(.17,3.86,'Realised gain can diverge\nalmost surely',color='#15493d',fontsize=11.5,fontweight='bold',va='center')
    ax.text(1.66,1.02,'No divergent mean',color='#3c4659',fontsize=11,fontweight='bold',ha='center')
    ax.text(1.73,2.98,'Mean and conditional gain',color='#77401d',fontsize=10.25,fontweight='bold',rotation=26,ha='center',va='center')
    ax.scatter([1],[1],s=27,facecolors='white',edgecolors=blue,linewidths=1.2,zorder=5)
    ax.scatter([.75],[1.5],s=30,c=warm,edgecolors='#fff',linewidth=.6,zorder=6)
    ax.annotate('Example 2',xy=(.75,1.5),xytext=(.08,2.06),arrowprops=dict(arrowstyle='->',lw=.75,color=warm),fontsize=10.3,color=warm)
    ax.text(2.01,4.62,'$p=2s$',color=teal,rotation=26,ha='center')
    ax.text(1.98,2.25,'$p=2s-1$',color=blue,rotation=26,ha='center')
    fig.savefig(folder / 'phase.png',dpi=425)
    plt.close(fig)

    # Exact frontiers.
    fig,ax=plt.subplots(figsize=(6.43,2.57))
    fig.subplots_adjust(left=.092,right=.982,bottom=.22,top=.95)
    h=[p for p in hh if p[0]<=11.5]
    x,y=np.array([(float(p[0]),float(p[1])) for p in h]).T
    ax.plot(x,y,color=blue,lw=1.6,zorder=4,marker='o',markersize=2.45)
    u,v=np.array([(float(p[0]),float(p[1])) for p in base]).T
    xx,yy=np.array([(float(p[0]),float(p[1])) for p in fixedh if p[0]<=11.5]).T
    ax.plot(xx,yy,color=teal,lw=1.5,ls='-.',zorder=3)
    ax.plot(np.append(u,11),np.append(v,v[-1]),color=warm,ls='--',lw=1.4)
    ax.scatter([4],[float(g)],s=30,c=teal,zorder=5,edgecolor='white',lw=.6)
    ax.plot([4,4],[0,float(g)],color=teal,linewidth=.8,ls=':')
    ax.text(6.7,7.02,'Adaptive stopping',color=blue,ha='left',fontsize=11.5)
    ax.text(6.7,4.72,'Fixed batches',color=teal,fontsize=11.5)
    ax.text(6.7,2.58,'At most one probe',color=warm,ha='left',fontsize=11.5)
    ax.annotate('4 J, 5.160 units',xy=(4,float(g)),xytext=(.6,6.6),arrowprops=dict(arrowstyle='->',lw=.7,color=teal),fontsize=10.4,color=teal)
    ax.set(xlim=(0,10),ylim=(0,7.92),xticks=np.arange(0,11,2),yticks=[0,2,4,6],xlabel='Expected energy budget (J)',ylabel='Expected gain')
    ax.grid(axis='y',color='#e5e7e8',lw=.75)
    fig.savefig(folder / 'budget.png',dpi=425)
    plt.close(fig)

    # Figures for the correlated sensors.
    def read(i):return np.genfromtxt(out / f'ex{i}.csv',names=True,delimiter=',')
    def new(h=2.68):
        f,ax=plt.subplots(figsize=(6.4,h))
        f.subplots_adjust(left=.111,bottom=.21,right=.973,top=.95)
        ax.grid(axis='y',color='#dde2e5',linewidth=.7,zorder=-1)
        return f,ax
    def store(f,stem):
        f.savefig(folder / (stem+'.png'), dpi=380)
        plt.close(f)
    f,ax=new(2.84)
    z=read(6)
    ax.set(xlim=(0,8.1),ylim=(.46,1.025),xticks=np.arange(9),yticks=[.5,.6,.7,.8,.9,1],ylabel='Probability correct',xlabel=r'Inverse model temperature  $\beta$')
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    for s,c,mark,ls in [('stationary',blue,'o','-'),('MAP',teal,'D','-'),('terminal',warm,'s','--')]:
        ax.plot(z['beta'],z[s],color=c,marker=mark,lw=1.6,ls=ls,ms=3.6 if s!='terminal' else 3, mfc='white' if s=='terminal' else c)
    ax.text(4.05,.925,'One equilibrium draw',color=blue)
    ax.annotate('Full record after eight sweeps',xy=(2,.806),xytext=(2.75,.832),arrowprops=dict(arrowstyle='-',color=teal),color=teal)
    ax.annotate('Eighth sign alone',xy=(1,.69),xytext=(1.78,.592),arrowprops=dict(arrowstyle='-',color=warm),color=warm)
    store(f,'temperature')
    f,ax=new(2.8)
    z=read(2)
    for den,c,mark,ls in [(2,blue,'o','-'),(8,teal,'s','--'),(32,warm,'D','-.')]:
        t=z[z['den']==den]
        ax.plot(t['n'],t['MAP'],lw=1.5,ls=ls,color=c)
        ax.scatter(t['n'],t['MC'],s=18,marker=mark,fc='white',ec=c,zorder=5,lw=1.3)
        ax.text(33,t['MAP'][-1]-.012,r'$\gamma=1/'+str(den)+'$',color=c)
    ax.set(xlim=(-.1,38.2),ylim=(.48,1),xticks=[1,4,8,16,24,32],yticks=[.5,.6,.7,.8,.9,1],ylabel='Probability correct',xlabel='Paid Gibbs sweeps')
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    store(f,'sweeps')
    f,ax=new(2.7)
    x=np.arange(1,65)
    for power,c,ls in [(.75,warm,'-'),(1,blue,'--'),(1.25,teal,'-.')]:
        y=np.cumsum(2**(x*(1-power)))
        ax.semilogy(x,y,lw=1.75,ls=ls,color=c)
        ax.text(65,y[-1]*.80,'$p='+str(power)+'$',color=c)
    ax.set(xlim=(0,75),ylim=(.68,1e6),xticks=[1,8,16,24,32,40,48,56,64],yticks=[1,10,100,1000,10000,100000,1000000],ylabel='Total charge (log scale)',xlabel='Selected tasks')
    store(f,'boundary')

