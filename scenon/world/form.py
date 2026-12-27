"""Fit a reference's edge language to existing movable solids before either bake."""
from copy import deepcopy

import numpy as np

from scipy.ndimage import label

from .ops import expand
from .voxel import _grid
from .primitives import _bounds


def _panel(part, form, detail, strength, pitch):
    """Replace a rectangular section with a bounded stack of profile rings."""
    x, y, z = (v / 2 for v in part['size'])
    if min(x, y, z) < .8 * pitch:
        return  # Keep thin surface decoration and joinery.
    power = {'round': .75, 'bevel': .59, 'square': .055}[form] * strength
    power = max(.03, power * (min(x, z) / max(x, z)) ** .4)
    # Tall supports have a constant bearing face. Wide panels get a shaped edge.
    lip = min(x, z, y) * (.33 + .38 * detail) * strength
    if min(x,z) < max(x,z) * .2:
        lip *= .4
    if y > 1.3 * max(x, z):
        levels = [(-y, 0), (y, 0)]
    elif form == 'square':
        # A recessed course runs around the middle of the slab.
        levels = [(-y, 0), (-.36*y, 0), (-.26*y, lip), (.26*y, lip), (.36*y, 0), (y, 0)]
    else:
        levels = [(-y, lip), (-y + lip, 0), (y - lip, 0), (y, lip)]
    del part['size']
    part.update(op='loft', segments=20 if form == 'round' else 8,
                rings=[[x-inset, z-inset, height, 0, 0, power] for height, inset in levels])


def _reshape(part, form, detail, strength, pitch):
    if part.get('cut'):
        return  # A cut may pass through the new contour.
    op = part['op']
    if op == 'box':
        _panel(part, form, detail, strength, pitch)
    elif op == 'loft':
        target = {'round': 1., 'bevel': .65, 'square': .075}[form]
        for row in part['rings']:
            row.extend([0, 0, 1][len(row)-3:])
            row[5] += (target - row[5]) * strength
        part['segments'] = 24 if form == 'round' else 8
    elif op == 'revolve' or (op == 'rod' and sum(a != b for a,b in zip(part['a'], part['b'])) == 1):
        part['segments'] = {'round': 24, 'bevel': 8, 'square': 4}[form]


def _islands(parts, pitch):
    cells, _ = _grid(parts, pitch)
    return label(cells != 0)[1]



def _vertical(tile):
    """Project ink length onto each tile axis. Ignore isolated dots."""
    x = sum(abs(a-c) * w for a, _, c, _, w, _ in tile)
    y = sum(abs(b-d) * w for _, b, _, d, w, _ in tile)
    return y / (x+y) if x+y else .5


def _apron(parts, bounds, pitch, form, detail, strength, vertical):
    """Extend broad, horizontal bearing surfaces with inset profiled aprons."""
    if len(parts) > 510 or strength == 0:
        return []
    span = bounds[1] - bounds[0]
    choices = []
    for part in parts:
        if part.get('cut') or any(part.get('rot', [])):
            continue
        repeat = part.get('repeat', {})
        if repeat.get('turn') or repeat.get('step', [0, 0, 0])[1]:
            continue
        center = np.array(part.get('at', [0, 0, 0]), dtype=float)
        if part['op'] == 'box':
            size = np.array(part['size'], dtype=float)
            step = np.array(repeat.get('step', [0, 0, 0]))
            if np.any(abs(step) > 1.6*size):
                continue
            travel = step * (repeat.get('count', 1)-1)
            center += travel/2
            center[1] -= size[1]/2
            width, depth = (size + abs(travel))[[0, 2]]
        elif part['op'] == 'loft' and not repeat:
            row = part['rings'][0]
            if len(row) > 6 or row[2] != min(r[2] for r in part['rings']):
                continue
            x, z, base, dx, dz = (row + [0, 0])[:5]
            center += [dx, base, dz]
            width, depth = 2*x, 2*z
        else:
            continue
        clearance = center[1] - bounds[0, 1]
        if (width >= .45*span[0] and depth >= .45*span[2]
                and min(width,depth) >= 14*pitch and clearance > 3*pitch):
            choices.append((clearance, center, width, depth, part['color']))
    if not choices:
        return []
    clearance, center, width, depth, color = min(choices, key=lambda row: row[0])
    drop = min(clearance*.68, min(width,depth)*.4) * strength
    if drop < 1.5*pitch:
        return []
    high = vertical > .62
    count = 1 + round(5*detail) if high else 1
    if form == 'square':
        edge = [(0,1),(.21,1),(.21,.68),(.34,.68),(.34,.33),(.66,.33),(.66,.68),(.79,.68),(.79,1),(1,1)]
    elif form == 'bevel':
        edge = [(0,1),(.18,1),(.4,.24),(.6,.24),(.82,1),(1,1)]
    else:
        edge = [(t/8, .59 + (-.41 if high else .41) * np.cos(np.pi*t/4)) for t in range(9)]
    result = []
    for angle, length, cross in ((0,width,depth), (90,depth,width)):
        n = min(count, max(1, int(length/(7*pitch))))
        # The two paired skirts overlap at the corners, well inside the panel.
        outline = [((i+t)/n, h) for i in range(n) for t,h in edge[:-1]] + [edge[-1]]
        points = [[float((t-.5)*length*.63), float(-drop*h)] for t,h in outline]
        points += [[float(length*.315), pitch*.6], [-float(length*.315), pitch*.6]]
        axis = np.array([0,0,1] if not angle else [1,0,0])
        result.append(dict(op='extrude', rot=[0,angle,0], color=color, points=points,
                           depth=1.5*pitch, at=(center-axis*(cross*.29+.75*pitch)).tolist(),
                           repeat=dict(count=2, step=(axis*cross*.58).tolist())))
    return result


def adapt(room, items, profile):
    """Restyle movable prototypes without moving nodes, splitting instances or altering paint."""
    form = profile['form']
    strength, detail = profile.get('strength', 1.), profile.get('detail', .5)
    if form not in ('round', 'bevel', 'square') or any(
            type(x) not in (int, float) or not 0 <= x <= 1 for x in (strength, detail)):
        raise ValueError('Expected round, bevel or square and strength/detail in [0,1]')
    result = deepcopy(room)
    changed, skipped = [], []
    count = 0
    vertical = _vertical(profile.get('tile', []))
    nodes = result['instances']
    movable = {row['asset'] for row in nodes if row['id'] in items}
    fixed = {row['asset'] for row in nodes if row['id'] not in items}
    for name in sorted(movable):
        if not strength:
            continue
        asset = result['assets'][name]
        if name in fixed:
            skipped.append(name)
            continue
        source = asset['parts']
        proposal = deepcopy(source)
        pitch = asset.get('pitch', 0.)
        for part in proposal:
            _reshape(part, form, detail, strength, pitch)
        # Rotated corners can change the footprint or lift the whole assembly.
        # Leave the original intact if a generated profile no longer fits.
        base = expand(source)
        original = _bounds(base)
        components = _islands(base, pitch)
        proposal.extend(_apron(source, original, pitch, form, detail, strength, vertical))
        # If a rounded corner breaks a joint, restore lower bearing pieces.
        for attempt in range(2):
            try:
                candidate = expand(proposal)
                bounds = _bounds(candidate)
                if (abs(original[0, 1] - bounds[0, 1]) <= 1e-6
                        and np.max(abs(original - bounds)) <= pitch
                        and _islands(candidate, pitch) <= components):
                    break
            except ValueError:
                pass
            if attempt == 0:
                threshold = original[0, 1] + .33 * (original[1, 1] - original[0, 1])
                for i, part in enumerate(source):
                    if proposal[i] != part and _bounds(expand([part]))[0, 1] < threshold:
                        proposal[i] = part
        else:
            skipped.append(name)
            continue
        if proposal == source:
            skipped.append(name)
            continue
        asset['parts'] = proposal
        changed.append(name)
        count += sum(a != b for a,b in zip(source,proposal)) + len(proposal)-len(source)
    return result, dict(changed_assets=changed, changed_parts=count, skipped_assets=skipped,
                        changed_instances=[row['id'] for row in nodes if row['asset'] in changed])
