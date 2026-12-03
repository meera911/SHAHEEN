"""Recognize an overtaking completion that was already alongside when observation began."""
from collections import defaultdict
from dataclasses import dataclass

from shoulder_pass_geometry import OVERLAP, runs


@dataclass(frozen=True)
class Position:
    frame: int
    actor_y: float
    peer_y: float
    actor_height: float
    peer_height: float
    lateral: float

    @property
    def gap(self):
        return self.actor_y-self.peer_y

    @property
    def height(self):
        return (self.actor_height+self.peer_height)/2

    @property
    def lead(self):
        return self.gap/self.height


def _completion(sequence, fps):
    """Find two alongside samples followed by two observed clearance samples."""
    for i, start in enumerate(sequence[:-4]):
        following = sequence[i+1]
        if abs(start.lead) > .35 or abs(following.lead) > .50:
            continue
        for j in range(i+4, len(sequence)):
            end = sequence[j]
            if end.frame-start.frame < .8*fps:
                continue
            last_two = sequence[j-1:j+1]
            if any(p.gap < max(p.actor_height,p.peer_height) for p in last_two):
                continue
            if end.actor_y-start.actor_y < .8*start.height or end.peer_y-start.peer_y < -.1*start.height:
                continue
            # For a fixed road-plane separation under perspective, the contact-point
            # gap scales approximately with the product of the two apparent heights.
            # Require the separation to grow even after removing that scale change.
            def relative_gain(p):
                initial_scale = start.actor_height*start.peer_height
                corrected_gap = p.gap*initial_scale/(p.actor_height*p.peer_height)
                return (corrected_gap-start.gap)/start.height
            if min(relative_gain(p) for p in last_two) < .45:
                continue
            return dict(first=start.frame,last=end.frame,evidence=end.frame,
                        initial_lead=round(start.lead,3),final_lead=round(end.lead,3),
                        motion_basis='alongside_to_clear',
                        corrected_gain=round(relative_gain(end),3))
    return None


def additional_passes(rows, direction, fps, stride, existing=()):
    """Return additional episodes for one shoulder panel after strict order-reversal scoring.

    The input panel must already exclude actors in other regions from the lane.
    Each sample supplies both tracks and a valid road alignment. Their lateral
    ordering must stay fixed. No boxes are interpolated between observations.
    """
    sign = -1 if direction=='up' else 1
    pairs = defaultdict(list)
    for row in rows:
        if not row['aligned']:
            continue
        shoulders = [v for v in row['vehicles'] if v['overlap']>=OVERLAP]
        peers = [v for v in row['vehicles'] if v['lane']]
        for actor in shoulders:
            for peer in peers:
                lateral = 2*(actor['x']-peer['x'])/(actor['width']+peer['width'])
                if actor['track']==peer['track'] or not .45<=abs(lateral)<=2.5:
                    continue
                if min(actor['height'],peer['height'])<8:
                    continue
                point=Position(row['frame'],sign*actor['y'],sign*peer['y'],
                               actor['height'],peer['height'],lateral)
                pairs[actor['track'],peer['track'],lateral>0].append((row['frame'],point))
    events=[]
    for (actor,peer,_), samples in pairs.items():
        for run in runs(samples,stride):
            candidate=_completion([p for _,p in run],fps)
            if candidate and not any(e['actor']==actor and e['peer']==peer
                                     and e['first']<=candidate['last'] and candidate['first']<=e['last']
                                     for e in existing):
                events.append(dict(actor=actor,peer=peer,**candidate))
    return sorted(events,key=lambda e:(e['first'],e['evidence'],e['actor'],e['peer']))
