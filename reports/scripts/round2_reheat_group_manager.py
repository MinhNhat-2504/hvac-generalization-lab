"""Input-only group manager. No temperature learner, weights or commands.

Fit uses past dose-difference inputs. The reused grouping helper's availability
argument is INPUT arrival time here, never a temperature-label timestamp.
"""
import numpy as np
from round2_reheat_groups import fit_groups,complete_link_groups

CUTS=tuple(range(288,1152,144))


class SplitGroupManager:
    def __init__(self,shapes,cuts=CUTS,start=288,split_enabled=True):
        self.shapes=int(shapes);self.cuts=tuple(cuts);self.start=int(start);self.split_enabled=bool(split_enabled)
        if self.shapes<1:raise ValueError('No shapes')
        self.reset()

    def reset(self):
        self.history=[];self.origins=[];self.fit=None;self.last_index=None;self.partition=[]
        self.banned=np.zeros((self.shapes,self.shapes),dtype=bool)

    def receive(self,values,index,eligible):
        h=np.asarray(values,dtype=float);index=int(index)
        if h.shape!=(self.shapes,) or not np.isfinite(h).all():raise ValueError('Invalid dose input')
        if self.last_index is not None and index<=self.last_index:raise ValueError('Input time must increase')
        self.last_index=index;refit=False
        # Fit BEFORE considering or storing the newly arrived input row.
        if index in self.cuts:
            past=np.asarray(self.history).reshape(-1,self.shapes);origins=np.asarray(self.origins)
            self.fit=fit_groups(past,np.zeros((len(past),1)),origins,origins,index);refit=True
            if self.fit['latest_fit_origin'] is not None and self.fit['latest_fit_origin']>=index:raise ValueError('Future input leaked into fit')
        supported=np.zeros(self.shapes,dtype=bool);graph=np.zeros((self.shapes,self.shapes),dtype=bool);alerts=[];new_bans=[]
        active=bool(eligible and index>=self.start and self.fit is not None and self.fit['status']=='past_input_groups' and self.fit['supported_shapes']>0)
        if self.fit is not None and self.fit['status']=='past_input_groups':
            for g in self.fit['groups']:
                supported[g]=True;graph[np.ix_(g,g)]=True
            graph &= ~self.banned
        if refit:
            self.partition=complete_link_groups(graph,supported)
        if active:
            used={(i,j) for g in self.partition for pos,i in enumerate(g) for j in g[pos+1:]}
            for pair in self.fit['pairs']:
                i,j=pair['left'],pair['right']
                if (i,j) not in used:continue
                relative=abs(h[j]-pair['positive_scale']*h[i]-pair['nuisance_coefficients'][0])/pair['training_residual_rms']
                if relative>.01:
                    alerts.append(dict(left=i,right=j,relative_contrast=float(relative)))
                    if self.split_enabled:
                        self.banned[i,j]=self.banned[j,i]=True;new_bans.append([i,j]);graph[i,j]=graph[j,i]=False
            # Subdivide existing blocks only. A split must not silently create
            # a new, untested cross-block merge. Re-merging is considered only
            # at scheduled refits, and a banned pair remains banned to reset.
            groups=[]
            for g in self.partition:
                inside=np.zeros(self.shapes,dtype=bool);inside[g]=True
                groups.extend(complete_link_groups(graph,inside))
            self.partition=[g.copy() for g in groups]
            unresolved=np.flatnonzero(~supported).tolist()
        else:
            # A singleton here is an unresolved fallback, not a claim that its
            # physical threshold has been distinguished from all other shapes.
            groups=[[i] for i in range(self.shapes)];unresolved=list(range(self.shapes))
        before=len(self.history)
        if eligible and index>=self.start:
            self.history.append(h.copy());self.origins.append(index)
        return dict(index=index,active=active,groups=groups,unresolved=unresolved,alerts=alerts,new_bans=new_bans,
            banned_pairs=int(np.triu(self.banned,1).sum()),refit=refit,fit_cut=None if self.fit is None else self.fit['cut'],
            latest_fit_origin=None if self.fit is None else self.fit['latest_fit_origin'],
            history_rows_before=before,history_rows_after=len(self.history))


def pair_count(groups):return sum(len(g)*(len(g)-1)//2 for g in groups)
