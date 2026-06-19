"""Closed curves formed by the intersections of two planar polylines,
plus an enclosure test for a point cloud.

ground==9          exact crossing predicates / intersection points
bentley_ottmann==8 O(n log n) boolean pre-check (point reporting was
                   removed from bentley_ottmann in v7, so the crossing
                   coordinates themselves come from ground's kernel)

Pipeline:
  1. find all transversal crossings A x B   (exact, bbox-prefiltered)
  2. split both curves at the crossings -> arcs of a planar multigraph
  3. half-edge face walk; bounded faces (CCW, area > 0) are the closed curves
  4. even-odd point-in-polygon for the enclosure test
"""
import math
from ground.base import get_context, Relation
from bentley_ottmann.planar import segments_cross_or_overlap

_ctx = get_context()
_P, _S = _ctx.point_cls, _ctx.segment_cls


# ----------------------------------------------------------------- step 1
def _fraction(p0, p1, q):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    t = ((q[0] - p0[0]) * dx + (q[1] - p0[1]) * dy) / (dx * dx + dy * dy)
    return min(1.0, max(0.0, t))


def _crossings(A, B):
    """Transversal crossings as (sA, sB, (x, y)),  s = seg_index + fraction."""
    out = []
    for i, (a0, a1) in enumerate(zip(A, A[1:])):
        xlo, xhi = sorted((a0[0], a1[0]))
        ylo, yhi = sorted((a0[1], a1[1]))
        sa = _S(_P(*a0), _P(*a1))
        for j, (b0, b1) in enumerate(zip(B, B[1:])):
            if (max(b0[0], b1[0]) < xlo or min(b0[0], b1[0]) > xhi or
                    max(b0[1], b1[1]) < ylo or min(b0[1], b1[1]) > yhi):
                continue
            sb = _S(_P(*b0), _P(*b1))
            if _ctx.segments_relation(sa, sb) is not Relation.CROSS:
                continue                       # tangential TOUCH bounds no area
            p = _ctx.segments_intersection(sa, sb)
            q = (float(p.x), float(p.y))
            out.append((i + _fraction(a0, a1, q), j + _fraction(b0, b1, q), q))
    return out


# ----------------------------------------------------------------- step 2
def _arcs_along(curve, events, eps=1e-12):
    """events: (node_id, s, point) on this curve -> arcs (n0, n1, pts)
    between consecutive crossings (dangling ends are dropped: they
    cannot belong to any cycle)."""
    ev = sorted(events, key=lambda e: e[1])
    arcs = []
    for (n0, s0, p0), (n1, s1, p1) in zip(ev, ev[1:]):
        pts = [p0]
        for k in range(int(math.floor(s0)) + 1, int(math.ceil(s1))):
            v = (float(curve[k][0]), float(curve[k][1]))
            if math.hypot(v[0] - pts[-1][0], v[1] - pts[-1][1]) > eps:
                pts.append(v)
        if math.hypot(p1[0] - pts[-1][0], p1[1] - pts[-1][1]) > eps:
            pts.append(p1)
        elif len(pts) > 1:
            pts[-1] = p1
        if len(pts) > 1:
            arcs.append((n0, n1, pts))
    return arcs


# ----------------------------------------------------------------- step 3
def _signed_area(poly):
    return 0.5 * sum(x0 * y1 - x1 * y0
                     for (x0, y0), (x1, y1) in zip(poly, poly[1:]))


def _bounded_faces(arcs):
    half = {}                                  # (arc, dir) -> (tail, head, pts)
    for k, (n0, n1, pts) in enumerate(arcs):
        half[(k, +1)] = (n0, n1, pts)
        half[(k, -1)] = (n1, n0, pts[::-1])

    rot = {}                                   # node -> outgoing, sorted by angle
    for h, (tail, _, pts) in half.items():
        ang = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
        rot.setdefault(tail, []).append((ang, h))
    for v in rot:
        rot[v].sort()
    order = {v: [h for _, h in lst] for v, lst in rot.items()}
    pos = {v: {h: i for i, h in enumerate(lst)} for v, lst in order.items()}

    def nxt(h):                                # interior kept on the left
        k, d = h
        head = half[h][1]
        return order[head][pos[head][(k, -d)] - 1]   # clockwise-next from twin

    faces, used = [], set()
    for h0 in half:                            # nxt is a permutation -> orbits
        if h0 in used:
            continue
        poly, h = [], h0
        while True:
            used.add(h)
            poly.extend(half[h][2][:-1])
            h = nxt(h)
            if h == h0:
                break
        poly.append(poly[0])
        if _signed_area(poly) > 0:             # CCW <=> bounded face
            faces.append(poly)
    return faces


def extract_closed_curves(A, B):
    """All closed curves of the arrangement of two polylines, as a list of
    closed polylines [(x, y), ...] (first point repeated at the end)."""
    A = [(float(x), float(y)) for x, y in A]
    B = [(float(x), float(y)) for x, y in B]
    segs = ([_S(_P(*p), _P(*q)) for p, q in zip(A, A[1:])] +
            [_S(_P(*p), _P(*q)) for p, q in zip(B, B[1:])])
    if not segments_cross_or_overlap(segs):    # fast global early-out
        return []
    X = _crossings(A, B)
    if len(X) < 2:
        return []
    arcs = (_arcs_along(A, [(n, sA, p) for n, (sA, _, p) in enumerate(X)]) +
            _arcs_along(B, [(n, sB, p) for n, (_, sB, p) in enumerate(X)]))
    return _bounded_faces(arcs)


# ----------------------------------------------------------------- step 4
def points_enclosed(points, closed_curve):
    """True iff every point lies strictly inside the closed curve (even-odd)."""
    poly = list(closed_curve)
    if poly[0] != poly[-1]:
        poly.append(poly[0])

    def inside(x, y):
        flag = False
        for (x0, y0), (x1, y1) in zip(poly, poly[1:]):
            if (y0 > y) != (y1 > y):
                if x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
                    flag = not flag
        return flag

    return all(inside(x, y) for x, y in points)


# ----------------------------------------------------------------- demo
if __name__ == "__main__":
    import numpy as np

    t = np.linspace(0.0, 4.0 * np.pi, 400)
    A = list(zip(t, np.sin(t)))                     # sine wave
    B = [(-1.0, 0.25), (14.0, 0.25)]                # horizontal chord

    loops = extract_closed_curves(A, B)
    print(f"{len(loops)} closed curves")            # expect 3 lobes
    for k, c in enumerate(loops):
        print(f"  loop {k}: {len(c):4d} pts, area = {_signed_area(c):+.4f}")

    probe = [(1.5, 0.6), (1.6, 0.7)]                # inside the first lobe
    for k, c in enumerate(loops):
        print(f"  probe enclosed by loop {k}: {points_enclosed(probe, c)}")