"""Room geometry from participant-visible maps; no simulator state required."""
import re
import cv2
import numpy as np

CV_EDGE_M=.2  # Public patched generator convention; cell counts are primary.
FLOOR_HEIGHT_M=3.  # Public generator convention, not effective thermal capacity.

def geometry(floor_plan,zone_map,assignments):
    floor=np.asarray(floor_plan);zone=np.asarray(zone_map)
    if floor.ndim!=2 or floor.shape!=zone.shape or not np.isfinite(floor).all() or not np.isfinite(zone).all():raise ValueError('Aligned finite 2D public maps required')
    if not set(np.unique(floor)).issubset({0,1,2}) or not set(np.unique(zone)).issubset({0,1,2}):raise ValueError('Unsupported public map encoding')
    for a in (floor,zone):
        if not all(np.all(edge==2) for edge in (a[0],a[-1],a[:,0],a[:,-1])):raise ValueError('Unpadded map: audit simulator padding before matching IDs')
    _,labels,stats,centroids=cv2.connectedComponentsWithStats((zone==0).astype(np.uint8),connectivity=4)
    rooms={};owners={}
    for ahu,names in assignments.items():
        for room in names:
            if not re.fullmatch(r'room_[1-9][0-9]*',room) or room in owners:raise ValueError('Invalid or duplicated public AHU room assignment')
            owners[room]=ahu
    if set(owners)!={f'room_{i}' for i in range(1,len(stats))}:raise ValueError('Map components do not match public room IDs')
    # Count boundary faces, not just boundary cells. Stacked floors are already
    # represented in the array; never multiply cell counts by num_floors.
    for i in range(1,len(stats)):
        rr,cc=np.nonzero(labels==i);faces=0
        for dr,dc in ((-1,0),(1,0),(0,-1),(0,1)):faces+=int(np.sum(labels[rr+dr,cc+dc]!=i))
        cells=int(stats[i,cv2.CC_STAT_AREA]);area=cells*CV_EDGE_M**2;room=f'room_{i}';vav=f'VAV_{i}'
        rooms[vav]=dict(room=room,ahu=owners[room],cells=cells,area_m2=area,volume_proxy_m3=area*FLOOR_HEIGHT_M,boundary_faces=faces,perimeter_proxy_m=faces*CV_EDGE_M,centroid_col_row=centroids[i].tolist())
    return labels,rooms

def native_observation(value,name,norms):
    n=norms.get(name,dict(sample_mean=0.,sample_variance=1.))
    return float(value)*float(np.sqrt(n['sample_variance']))+float(n['sample_mean'])
