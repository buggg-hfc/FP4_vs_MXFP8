"""Schema2 captured byte restoration, consumer-layout MXFP8 decoding and counts."""
from __future__ import annotations

import math
from numbers import Integral
import sys

import numpy as np

from .decoder import _array, _bf16_bits, _code_diagnostics, _element_table, _frequency


_NATIVE_TYPES = {
    "float16": "<f2", "float32": "<f4", "float64": "<f8", "bfloat16": "<u2",
    "uint8": "u1", "int8": "i1", "int16": "<i2", "int32": "<i4", "int64": "<i8",
    "bool": "?", "float8_e4m3fn": "u1", "float8_e5m2": "u1",
}


def _name(value):
    return str(value).removeprefix("torch.")


def _shape(d):
    items = d["shape"]
    if any(isinstance(x, bool) or not isinstance(x, Integral) or x < 0 for x in items):
        raise ValueError(f"Invalid logical shape {items!r}")
    return tuple(map(int, items))


def _as_typed(stored):
    kind = _name(stored["dtype"])
    if kind not in _NATIVE_TYPES:
        raise ValueError(f"Unsupported schema2 dtype {kind!r}")
    order = str(stored.get("byte_order", "")).lower()
    if sys.byteorder != "little" or ("big" in order and "endian" in order):
        raise ValueError("The schema2 byte representation must be little-endian")
    dtype = np.dtype(_NATIVE_TYPES[kind])
    shape = _shape(stored)
    raw = _array(stored["raw"])
    if raw.dtype != np.uint8 or raw.size != math.prod(shape) * dtype.itemsize:
        raise ValueError(f"Raw byte storage {raw.dtype} {raw.size} disagrees with {kind} shape {shape}")
    if "element_size" in stored and int(stored["element_size"]) != dtype.itemsize:
        raise ValueError("Schema2 element_size disagrees with declared dtype")
    return raw.reshape(-1).view(dtype).reshape(shape)


def restore_raw(stored):
    """Restore original logical numbers. Raw bytes already incorporate original strides."""
    kind = _name(stored["dtype"])
    a = _as_typed(stored)
    if kind == "bfloat16":
        return (a.astype(np.uint32) << 16).view(np.float32)
    if kind.startswith("float8_"):
        return _element_table(kind.removeprefix("float8_"))[a]
    return a


def _bf16_view(bits):
    try:
        import torch
    except ImportError:
        return (bits.astype(np.uint32) << 16).view(np.float32)
    return torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16)


def _axis(k, ndim):
    if not isinstance(k, Integral) or isinstance(k, bool) or not -ndim <= k < ndim:
        raise ValueError(f"Invalid axis {k!r} for rank {ndim}")
    return int(k) % ndim


def _ends(x):
    if x is None:
        return None
    a = np.asarray(x)
    if a.ndim != 1 or (a.size and a.dtype.kind not in "iu"):
        raise ValueError("Group ends must be a one-dimensional sequence of integers")
    ends = [int(e) for e in a]
    if any(e < prev for e, prev in zip(ends, [0] + ends)):
        raise ValueError("Group ends must be nonnegative, nondecreasing cumulative counts")
    return ends


def _trim(shape, axis, ends):
    dims = list(shape)
    if axis is not None and ends is not None:
        last = ends[-1] if ends else 0
        if last > dims[axis]:
            raise ValueError("Final group end exceeds the consumer token capacity")
        dims[axis] = last
    return tuple(dims)


def _output_meta(record, active, row_axis, ends):
    p = record["payload"]
    return {
        "consumer_shape": list(_shape(p)), "shape": list(active), "source_dtype": "uint8",
        "payload_dtype": _name(p["dtype"]), "consumer_row_axis": row_axis,
        "active_rows": (active[row_axis] if row_axis is not None else None), "group_ends": ends,
        "capacity_elements_excluded": math.prod(_shape(p)) - math.prod(active),
    }


def _producer_view(stored, origin, transform):
    shape = _shape(origin)
    raw = _as_typed(stored)
    if raw.dtype != np.uint8 or math.prod(shape) != raw.size:
        raise ValueError("FP8/scale bytes disagree with the producer's declared shape")
    axes = tuple(range(len(shape))) if transform == "reshape_or_identity" else tuple(transform)
    if sorted(axes) != list(range(len(shape))):
        raise ValueError(f"Invalid producer axis transform {transform!r}")
    perm_shape = tuple(shape[i] for i in axes)
    return raw.reshape(perm_shape).transpose(tuple(np.argsort(axes))), axes, perm_shape == _shape(stored)


def _partition(active, slices):
    if slices is None:
        return [None]
    parts = list(slices)
    if not parts:
        if math.prod(active) == 0:
            return []
        raise ValueError("Empty expert partition for a nonempty tensor")
    first = _axis(parts[0][0], len(active))
    cursor = 0
    for k, lo, hi in parts:
        if (_axis(k,len(active)) != first or lo != cursor or
            not isinstance(lo, Integral) or not isinstance(hi, Integral) or hi < lo):
            raise ValueError("Expert slices must be a contiguous partition of the active axis")
        cursor = hi
    if cursor != active[first]:
        raise ValueError("Expert slices do not span the active axis")
    return [(first, int(lo), int(hi)) for _, lo, hi in parts]


def _group_segments(shape, scales, axis, block, groups):
    """Return producer row range and physical axis-pair offset for each nonempty group."""
    if groups is None:
        physical = list(shape)
        physical[axis] = (shape[axis]+2*block-1)//(2*block)
        if scales.shape != tuple(physical)+(2,):
            raise ValueError(f"Scale shape {scales.shape}, expected {tuple(physical)+(2,)}")
        return [(0,shape[axis],0)]
    if len(shape)!=2 or axis!=0 or scales.ndim!=3 or scales.shape[1:]!=(shape[1],2):
        raise ValueError("Grouped MX requires [token,feature] FP8 and [pair,feature,2] scales")
    segments, start = [], 0
    for i, end in enumerate(groups):
        if end > shape[0]:
            raise ValueError("Producer group exceeds token capacity")
        offset = start//(2*block)+i
        if end > start:
            if offset+(end-start+2*block-1)//(2*block) > scales.shape[0]:
                raise ValueError(f"Scale bytes missing for expert segment {i}")
            segments.append((start,end,offset))
        start=end
    return segments


def _blocks(scales, axis, block, seg_start, offset, lows, highs, chunk):
    first = (lows[axis]-seg_start)//block
    last = (highs[axis]-seg_start+block-1)//block
    dims = [b-a for a,b in zip(lows,highs)]
    dims[axis] = last-first
    count = np.zeros(256,np.int64)
    for start in range(0,math.prod(dims),chunk):
        stop=min(start+chunk,math.prod(dims))
        # unravel_index coordinates may be strided; never mutate them in-place.
        coords=[a+lo for a,lo in zip(np.unravel_index(np.arange(start,stop),dims),lows)]
        idx=coords[axis]-lows[axis]+first
        coords[axis]=offset+idx//2
        raw=scales[tuple(coords)+(idx%2,)]
        count+=np.bincount(raw,minlength=256)
    if count[255]:
        raise ValueError(f"Found {count[255]} reserved E8M0 code 255 in active logical blocks")
    return count


def _format_stats(codes, scodes, fmt, slots=None):
    n=int(scodes.sum())
    metrics=dict(mx_scale_logical_groups=n, mx_scale_code255_count=int(scodes[255]),
                 mx_scale_positive_finite_count=n,mx_scale_inf_count=0,mx_scale_zero_count=0,
                 mx_scale_nan_count=0)
    if slots is not None:
        metrics.update(mx_scale_physical_slots=int(slots),mx_scale_padding_slots=int(slots)-n)
    ids=np.flatnonzero(scodes[:255])
    result={"metrics":metrics,"charts":{
        "mx_scale_code_hist":_frequency(np.arange(256),scodes,"E8M0 原始码字（活动逻辑块）"),
        "mx_scale_exponent_hist":_frequency(ids-127,scodes[ids],"E8M0 活动块的二进制指数")}}
    _code_diagnostics(result,codes,fmt)
    return result


def _run_region(codes, scales, dst, segments, axis, block, bounds, table, chunk, *, scales_only=False):
    code_hist = np.zeros(256,np.int64)
    scale_hist = np.zeros(256,np.int64)
    lower,upper=bounds
    for seg_start,seg_end,offset in segments:
        lo,hi=list(lower),list(upper)
        lo[axis],hi[axis]=max(lo[axis],seg_start),min(hi[axis],seg_end)
        if any(a>=b for a,b in zip(lo,hi)):
            continue
        scale_hist+=_blocks(scales,axis,block,seg_start,offset,lo,hi,chunk)
        if scales_only:
            continue
        selection=tuple(slice(a,b) for a,b in zip(lo,hi))
        q,out=codes[selection],dst[selection]
        for start in range(0,q.size,chunk):
            stop=min(start+chunk,q.size)
            coords=[a+b for a,b in zip(np.unravel_index(np.arange(start,stop),q.shape),lo)]
            idx=(coords[axis]-seg_start)//block
            coords[axis]=offset+idx//2
            exp=scales[tuple(coords)+(idx%2,)].astype(np.int32)-127
            raw=q.flat[start:stop]
            code_hist+=np.bincount(raw,minlength=256)
            with np.errstate(over="ignore",under="ignore",invalid="ignore"):
                values=np.ldexp(table[raw],exp)
            out.flat[start:stop]=_bf16_bits(values)
    return code_hist,scale_hist


def _consumer_ends(record):
    desc=record.get("group_list")
    if desc is None:
        return None
    values=restore_raw(desc)
    typ=record.get("consumer",{}).get("arguments",{}).get("group_list_type",0)
    if typ==1:
        if values.ndim!=1 or values.dtype.kind not in "iu" or np.any(values<0):
            raise ValueError("Invalid expert count list")
        return _ends(np.cumsum(values,dtype=np.int64))
    if typ!=0:
        raise ValueError(f"Unsupported group_list_type {typ!r}")
    return _ends(values)


def decode_record(record, metadata, *, chunk=262144, row_axis=None, expert_slices=None):
    """Return consumer-ordered values and metadata for one operand.

    row_axis identifies the consumer token dimension for routed activations. W may
    carry a group list without a token dimension. expert_slices is an optional
    full partition [(consumer_axis,start,end), ...] used for per-expert code counts.
    """
    if record.get("skipped"):
        return None, {"skipped": record.get("skipped")}
    if not isinstance(chunk,Integral) or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    p=record["payload"]
    consumer_shape=_shape(p)
    row_axis=_axis(row_axis,len(consumer_shape)) if row_axis is not None else None
    record_ends=_consumer_ends(record) if row_axis is not None else None
    if record["scale"] is None:
        active=_trim(consumer_shape,row_axis,record_ends)
        sliced=tuple(slice(0,s) for s in active)
        dtype=_name(p["dtype"])
        array=(_bf16_view(_as_typed(p)[sliced]) if dtype=="bfloat16" else restore_raw(p)[sliced])
        info=_output_meta(record,active,row_axis,record_ends)
        info.update(dtype=dtype,representation="stored_"+dtype)
        return array,info

    if str(record.get("scale_encoding","")).lower() not in {"e8m0","float8_e8m0fnu"}:
        raise ValueError(f"Unrecognized packed scale encoding {record.get('scale_encoding')!r}")
    prov=record["provenance"]
    events=[ev for ev in metadata["producer_events"] if ev["id"]==prov["producer_id"]]
    if len(events)!=1:
        raise ValueError("Missing or ambiguous producer event in schema2 metadata")
    event=events[0]
    codes,axes,same_axes=_producer_view(p,event["payload"],prov["payload_transform"])
    scales,_,_=_producer_view(record["scale"],event["scale"],prov["scale_transform"])
    fmt=_name(event["payload"]["dtype"]).removeprefix("float8_")
    if _name(p["dtype"]) not in {"float8_"+fmt,"uint8"}:
        raise ValueError("Producer FP8 element format disagrees with payload descriptor")
    table=_element_table(fmt)
    block=event["block_size"]
    if block!=32:
        raise ValueError(f"Unsupported schema2 MX block size {block!r}")
    groups=_ends(event.get("group_ends"))
    grouped=event.get("op")=="npu_grouped_dynamic_mx_quant" or groups is not None
    if grouped:
        if row_axis is None:
            record_ends=_consumer_ends(record)
        if groups is None:
            typ=record.get("consumer",{}).get("arguments",{}).get("group_list_type",0)
            if typ!=0:
                raise ValueError("Grouped producer omits group_ends with a non-cumulative consumer list")
            groups=record_ends
        if groups is None or (record_ends is not None and record_ends!=groups):
            raise ValueError("Missing or inconsistent grouped producer/consumer boundaries")
        axis=0 if event.get("op")=="npu_grouped_dynamic_mx_quant" else _axis(event["axis"],codes.ndim)
        if not same_axes or axis!=0:
            raise ValueError("Cannot locate grouped token rows after incompatible reshape")
        inferred_row=axes.index(0)
        if row_axis is not None and row_axis!=inferred_row:
            raise ValueError("Consumer token axis conflicts with grouped producer layout")
        row_axis=inferred_row
    else:
        axis=_axis(event["axis"],codes.ndim)
    ends=groups if grouped else record_ends
    active=_trim(consumer_shape,row_axis,ends)
    active_origin=list(codes.shape)
    if active != consumer_shape:
        if not same_axes:
            raise ValueError("Cannot trim capacity after a non-axis-preserving reshape")
        active_origin[axes[row_axis]]=active[row_axis]
    spans=_partition(active,expert_slices)
    if expert_slices is not None and not same_axes:
        raise ValueError("Expert subranges do not commute with this logical reshape")
    segments=_group_segments(codes.shape,scales,axis,block,groups)
    bits=np.empty(active_origin,dtype=np.uint16)
    full_bounds=([0]*codes.ndim,list(active_origin))
    total_codes=np.zeros(256,np.int64)
    total_scales=np.zeros(256,np.int64)
    per=[]
    for span in spans:
        lo,hi=list(full_bounds[0]),list(full_bounds[1])
        if span is not None:
            k,start,end=span
            lo[axes[k]],hi[axes[k]]=start,end
        ch,sh=_run_region(codes,scales,bits,segments,axis,block,(lo,hi),table,chunk)
        total_codes+=ch
        total_scales+=sh
        if span is not None:
            per.append(_format_stats(ch,sh,fmt))
    if expert_slices is not None and spans and axes[spans[0][0]]==axis:
        # A slot straddling a slice boundary counts just once in the full record.
        _,total_scales=_run_region(codes,scales,None,segments,axis,block,full_bounds,
                                   table,chunk,scales_only=True)
    if int(total_codes.sum())!=math.prod(active) or int(total_scales.sum())>scales.size:
        raise ValueError("Decoded region counts disagree with physical storage or logical extents")
    info=_output_meta(record,active,row_axis,ends)
    info.update(dtype="bfloat16",representation="decoded_mxfp8_bf16",element_format=fmt,
                scale_encoding="e8m0",scale_layout="group_start_floor_div64_plus_group_id" if grouped else "paired_axis_blocks",
                quant_axis=axis,consumer_quant_axis=axes.index(axis) if same_axes else None,
                block_size=block,scale_dtype=_name(record["scale"]["dtype"]),
                scale_shape=list(_shape(record["scale"])),producer_shape=list(codes.shape),
                _format_stats=_format_stats(total_codes,total_scales,fmt,scales.size))
    if expert_slices is not None:
        info["_slice_format_stats"]=per
    return _bf16_view(bits.transpose(axes).reshape(active)),info
