"""Parse version-2 module capture records in their saved consumer orientation."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import PurePosixPath
import re

import numpy as np

from .schema2_decode import decode_record, restore_raw


_CORE = {'weights.pt': 'W', 'activation.pt': 'A', 'activation_grad.pt': 'dY'}
_PATH = re.compile(r'(?:^|/)module_dump/step_(\d+)/rank_(\d+)/layer_(\d+)/([^/]+)/([^/]+)$')
_CONSUMERS = {'W': {'forward', 'dgrad'}, 'A': {'forward', 'wgrad'},
              'dY': {'dgrad', 'wgrad', 'dgrad_and_wgrad'}}
_EXPERT_MODULES = {'ffn.experts.gate_up_proj', 'ffn.experts.down_proj'}


def recognizes_schema2(path, obj):
    if not isinstance(obj, Mapping):
        return False
    # A declared core object must not fall back to generic traversal of its raw bytes.
    return (('identity' in obj or 'records' in obj) and
            (obj.get('schema_version') == 2 or ('metadata' in obj and 'routing' in obj) or
             _PATH.search(str(path)) is not None))


def _int(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{label} must be an integer')
    value = int(value)
    if value < 0:
        raise ValueError(f'{label} must be nonnegative')
    return value


def _identity(path, obj, path_meta):
    if _int(obj.get('schema_version'), 'schema_version') != 2:
        raise ValueError('Expected schema_version=2 in operand dump')
    ident, metadata = obj.get('identity'), obj.get('metadata')
    if not isinstance(ident, Mapping) or not isinstance(metadata, Mapping):
        raise ValueError('Schema2 identity and embedded metadata dictionaries are required')
    if 'schema_version' in metadata and metadata['schema_version'] != 2:
        raise ValueError('Metadata schema version disagrees with file version')
    dims = {k:_int(ident.get(k), k) for k in ('step','rank','layer','microbatch')}
    component, run = ident.get('module'), ident.get('precision')
    if not isinstance(component, str) or not component or run not in ('bf16','mxfp8'):
        raise ValueError('Invalid schema2 module or precision')
    for k, v in {**dims, 'module':component, 'precision':run}.items():
        if k in metadata and metadata[k] != v:
            raise ValueError(f'Embedded metadata and identity disagree on {k}')
    if path_meta.get('run') in ('bf16','mxfp8') and path_meta['run'] != run:
        raise ValueError('Path and schema2 identity disagree on precision')
    for k, v in dims.items():
        if path_meta.get(k) is not None and path_meta[k] != v:
            raise ValueError(f'Path and schema2 identity disagree on {k}')
    m = _PATH.search(path)
    if m and (tuple(map(int, m.groups()[:3])) != (dims['step'],dims['rank'],dims['layer'])
              or m.group(4) != component):
        raise ValueError('Module capture path and identity disagree')
    name = PurePosixPath(path).name
    if name not in _CORE:
        raise ValueError(f'Unknown schema2 core member {name!r}')
    return {**dims,'component':component,'run':run,'role':_CORE[name],'schema_version':2}, metadata


def _integers(seq, label):
    if isinstance(seq, Mapping):
        seq = restore_raw(seq)
    elif hasattr(seq, 'detach'):
        seq = seq.detach().cpu().numpy()
    arr = np.asarray(seq)
    if arr.ndim != 1 or (arr.dtype.kind not in 'iu' and arr.size):
        raise ValueError(f'{label} must be a 1D integer vector')
    return [_int(i, label) for i in arr.tolist()]


def _expert_ids(meta, component):
    ids = _integers(meta.get('expert_global_ids'), 'expert_global_ids')
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Missing or duplicate global expert IDs')
    entry = meta.get('parameter_layout', {}).get(component.rsplit('.',1)[-1], {})
    shape = entry.get('global_shape')
    if isinstance(shape,(list,tuple)) and len(shape)==3 and max(ids) >= int(shape[0]):
        raise ValueError('Expert ID outside declared global parameter layout')
    return ids


def _expert_partition(record, role, usage, expert_ids):
    shape = tuple(_int(n, 'payload shape') for n in record['payload']['shape'])
    if role == 'W':
        if len(shape) != 3 or shape[0] != len(expert_ids):
            raise ValueError('Expert weight axis 0 must correspond to expert_global_ids')
        return None, [(0,i,i+1) for i in range(len(expert_ids))]
    if len(shape) != 2:
        raise ValueError('Expected a two-dimensional expert activation or upstream gradient')
    # The captured Wgrad input-activation operand is stored as [K, grouped_tokens].
    row_axis = 1 if role=='A' and usage=='wgrad' else 0
    ends = _integers(record.get('group_list'), 'group_list')
    if len(ends) != len(expert_ids):
        raise ValueError('group_list length and expert_global_ids disagree')
    group_type = record.get('consumer',{}).get('arguments',{}).get('group_list_type')
    if group_type == 1:
        ends = list(map(int,np.cumsum(ends,dtype=object)))
    elif group_type != 0:
        raise ValueError(f'Unknown group_list_type {group_type!r}; cannot locate expert rows')
    if sorted(ends) != ends or ends[-1] > shape[row_axis]:
        raise ValueError('Expert cumulative ends outside the consumer token axis')
    return row_axis, [(row_axis,start,end) for start,end in zip([0]+ends[:-1],ends)]


def _route_digest(routing, ids, slices):
    """Hash named integer indices and actual row maps; routing weights are not identities.

    Both routing stages (top-k and local permutation) must be represented before
    declaring order evidence. Identical route evidence alone does not prove sample identity.
    """
    if not isinstance(routing,(list,tuple)):
        return {}
    h=hashlib.sha256()
    h.update(json.dumps([ids,[(start,stop) for _,start,stop in slices]]).encode())
    stages=set()
    found=False
    for i,event in enumerate(routing):
        if not isinstance(event,Mapping):
            continue
        restored={}
        for field in ('indices','row_map'):
            stored = event.get(field)
            if not isinstance(stored,Mapping):
                continue
            arr = np.asarray(restore_raw(stored))
            if arr.dtype.kind not in 'iu':
                raise ValueError(f'Routing field {i}/{field} is not an integer tensor')
            # Use actual integer values and order; never treat a routing-probability hash as an ID.
            h.update(json.dumps([i,event.get('event'),field,list(arr.shape)]).encode())
            h.update(np.ascontiguousarray(arr,dtype='<i8').view(np.uint8))
            restored[field]=arr
            found=True
        if set(restored)=={'indices','row_map'}:
            idx, perm = restored['indices'], restored['row_map']
            if (perm.ndim==1 and perm.size==idx.size and perm.size
                    and perm.min()==0 and perm.max()==perm.size-1
                    and np.unique(perm).size==perm.size):
                if idx.ndim==2:
                    stages.add('topk')
                elif idx.ndim==1 and perm.size>=slices[-1][2]:
                    stages.add('local')
    if not found:
        return {}
    result={'observed_routing_sha256':h.hexdigest()}
    if stages=={'topk','local'}:
        result['permutation_sha256']=h.hexdigest()
    return result


def _slice(array, axis, start, stop, squeeze):
    ix = [slice(None)]*array.ndim
    ix[axis] = start if squeeze else slice(start,stop)
    return array[tuple(ix)]


def iter_schema2(path, obj, *, path_meta, sample_evidence, issue):
    """Yield each actual dense operand or each disjoint global-expert slice once."""
    base, metadata = _identity(path,obj,path_meta)
    role, component = base['role'], base['component']
    layouts = metadata.get('parameter_layout', {})
    if not isinstance(layouts, Mapping):
        raise ValueError('Invalid parameter_layout')
    layout = layouts.get(component.rsplit('.',1)[-1], layouts.get('weight'))
    if layout is not None:
        # Only declared shard-coordinate metadata belongs in the comparison key.
        if not isinstance(layout,Mapping):
            raise ValueError('Invalid module parameter layout')
        base['parameter_layout'] = {k:layout[k] for k in ('global_shape','mesh','placements','offsets')
                                    if k in layout}
    records = obj.get('records')
    if not isinstance(records,(list,tuple)):
        raise ValueError('Schema2 records must be an ordered sequence')
    is_expert = component in _EXPERT_MODULES
    if 'expert' in component.lower() and not is_expert:
        raise ValueError(f'Unknown expert layout {component!r}')
    expert_ids = _expert_ids(metadata,component) if is_expert else []
    if not records:
        issue('records','No operand records in this file')
    for i,record in enumerate(records):
        key=f'records[{i}]'
        try:
            if not isinstance(record,Mapping):
                raise ValueError('Record must be a dictionary')
            if record.get('skipped'):
                issue(key, 'Capture marked skipped: ' + str(record.get('reason','reason unavailable')))
                continue
            call_id = _int(record.get('call_id'),'call_id')
            phase, usage = record.get('phase'), record.get('consumer_role')
            if usage not in _CONSUMERS[role] or phase != ('forward' if usage=='forward' else 'backward'):
                raise ValueError(f'Unknown {role} consumer view {phase!r}/{usage!r}')
            if is_expert and usage=='dgrad_and_wgrad':
                raise ValueError('Ambiguous combined expert gradient view')
            if record['scale'] is None:
                dtype=str(record['payload']['dtype']).removeprefix('torch.')
                if dtype not in {'bfloat16','float16','float32','float64'}:
                    raise ValueError(f'Unscaled {dtype} is not a supported native real operand')
            elif base['run']=='bf16':
                raise ValueError('Declared BF16 capture contains a scaled operand')
            row_axis, partitions = _expert_partition(record,role,usage,expert_ids) if is_expert else (None,None)
            array, info = decode_record(record, metadata, row_axis=row_axis, expert_slices=partitions)
            if array is None:
                issue(key,'No operand returned by decoder')
                continue
            evidence=dict(sample_evidence)
            if row_axis is not None:
                evidence.update(_route_digest(obj.get('routing'),expert_ids,partitions))
            # The BF16 dense backward kernel consumes one dY for both products.
            # Its [T,O] storage directly matches the MX dgrad view; the MX wgrad
            # view [O,T] is kept separately, without duplicating the BF raw record.
            pairing = 'dgrad' if usage=='dgrad_and_wgrad' else usage
            common={**base,**info,'phase':phase,'consumer_role':usage,
                    'consumer_op':record.get('consumer',{}).get('op'),
                    'pair_consumer_role':pairing,'call_id':call_id,'record_index':i,
                    'name':f'{role}/{phase}/{usage}',
                    'pair_id':f'schema2/{phase}/{pairing}/{role}',
                    'identity_evidence':evidence}
            slices_format=common.pop('_slice_format_stats',None)
            if not is_expert:
                yield {**common,'expert':None,'key':key,'shape':list(array.shape)},array
                continue
            # The packed-format counts of an entire local shard must not be
            # attached to every expert. Each slice has its own format diagnostics.
            common.pop('_format_stats',None)
            if slices_format is not None and len(slices_format)!=len(partitions):
                raise ValueError('Decoded format-stat slice count does not match expert partition')
            for pos, (expert,(axis,start,end)) in enumerate(zip(expert_ids,partitions)):
                values = _slice(array,axis,start,end,role=='W')
                item={**common,'expert':expert,'expert_slot':pos,'slice_axis':axis,
                      'slice_start':start,'slice_end':end,'key':f'{key}/expert={expert}',
                      'shape':list(values.shape)}
                if slices_format is not None:
                    item['_format_stats']=slices_format[pos]
                yield item,values
        except (ValueError,KeyError,TypeError,IndexError) as exc:
            issue(key,f'Schema2 operand skipped: {exc}')
