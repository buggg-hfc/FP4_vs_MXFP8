"""Identify stored tensor values and explicitly described MXFP8 operands."""
from __future__ import annotations

import fnmatch
import hashlib
import io
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

import numpy as np

from .decoder import decode_mx, dtype_name


_SUFFIXES = {".pt", ".pth", ".npy", ".npz", ".safetensors"}
_REAL = {"float64", "float32", "float16", "bfloat16"}
_ALIGN = {"sample_id":"sample_id","sample_ids":"sample_ids","batch_uid":"batch_uid",
          "input_ids":"token_ids","token_ids":"token_ids","token_ids_sha256":"token_ids_sha256",
          "sample_ids_sha256":"sample_ids_sha256","routing_indices":"route_indices",
          "route_indices":"route_indices","route_ids":"route_ids","expert_permutation":"expert_permutation",
          "expert_token_indices":"expert_token_indices","routing_indices_sha256":"route_indices_sha256",
          "sample_ids_hash":"sample_ids_hash","token_ids_hash":"token_ids_hash","input_ids_hash":"token_ids_hash",
          "input_ids_sha256":"token_ids_sha256","token_positions":"token_positions","expert_indices":"expert_indices",
          "route_indices_sha256":"route_indices_sha256","permutation_sha256":"permutation_sha256"}
_DIMS = {
    "step": r"(?:global[_-]?)?steps?",
    "rank": r"(?:global[_-]?)?rank",
    "layer": r"(?:layers?|blocks?)",
    "microbatch": r"(?:micro[_-]?batch(?:[_-]?id)?|mb)",
    "expert": r"experts?",
}
_NUM_RE = {k: re.compile(r"(?<![a-z0-9])" + v + r"[ _./-]*(\d+)(?![a-z0-9])", re.I)
           for k,v in _DIMS.items()}
# A tensor-parallel rank and a global device rank may have different values.
_NUM_RE["rank"] = re.compile(r"(?<![a-z0-9])(?<!tp_)(?<!dp_)(?<!ep_)(?<!pp_)(?<!local_)"
                             r"(?:global[_-]?)?rank[ _./-]*(\d+)(?![a-z0-9])",re.I)
_FIELDS = {**{k:(k,k+"_id",k+"_idx") for k in _DIMS},
           "step":("global_step","step","step_id"),"rank":("global_rank","rank","rank_id"),
           "microbatch":("microbatch","micro_batch","micro_batch_id","microbatch_id","mb"),
           "component":("component","module_name","module"), "role":("role","tensor_role"),
           "run":("run","run_name"),"expert":("expert","expert_id","expert_idx")}
_ROLES = {
    "dA": ("activation_gradients","activation_gradient","activation_grads","activation_grad",
           "grad_activations","grad_activation","input_grad","input_gradient","grad_input","da","dx"),
    "dW": ("weight_gradients","weight_gradient","weights_grad","weight_grads","weight_grad",
           "grad_weight","grad_weights","weight.grad","param_grad","parameter_grad","param_grads","dw","wgrad"),
    "dY": ("output_gradients","output_gradient","output_grads","output_grad","grad_output","dy"),
    "logits": ("logits","lm_logits","next_token_logits"),
    "A": ("activations","activation","inputs","input","hidden_states","a"),
    "W": ("parameters","params","weights","weight","w"),
    "Y": ("outputs","output","y"),
}
_ROLE_PATTERNS = {k:re.compile(r"(?:^|[./_\[\]-])(?:"+
                                 "|".join(map(re.escape,alts))+r")(?=$|[./_\[\]-])",re.I)
                  for k,alts in _ROLES.items()}
_AUX = re.compile(r"(?:^|[./_\[\]-])(?:scale(?:s|inv|inverse|factor)?|amax|"
                  r"zero[_-]?point|metadata|meta|encoding|exponents?|indices|index|mask|"
                  r"token_ids|labels|rng|stride|shape|offsets?|inv[_-]?scale|absmax|numel|std|mean|rms|variance|min|max)(?=$|[./_\[\]-])",re.I)
_COMPONENT = re.compile(r"(?:^|[/.])((?:self_attn|attn|attention|mlp|ffn|moe|router|"
                        r"shared_experts?|experts?|embed_tokens|lm_head|norm)(?:[./][a-z0-9_]+)*)", re.I)
_FORMAT_RUN = re.compile(r"(?<![a-z0-9])(mxfp8|bf16|bfloat16)(?![a-z0-9])",re.I)
_META_KEYS = {"meta","metadata","encoding","quantization","quant_config","mx_encoding","config"}
_FIELDS_ALLOWED = {*_DIMS,"role","component","run","name","pair_id"}


def supported_path(name):
    return PurePosixPath(str(name).replace("\\","/")).suffix.lower() in _SUFFIXES


def _role(s):
    s = re.sub(r"(?<![a-z0-9])(?:wq|wkv)_[ab](?![a-z0-9])", "projection", s, flags=re.I)
    return next((role for role,rgx in _ROLE_PATTERNS.items() if rgx.search(s)),None)


def _run(path):
    for seg in reversed(path.split("/")):
        vals = {m.lower().replace("bfloat16","bf16") for m in _FORMAT_RUN.findall(seg)}
        if len(vals) == 1:
            return vals.pop()
    return "unknown"


def _component(path, key, role):
    # Prefer the tensor key (e.g. model.layers.0.attn.wq_a.weight) over an archive name.
    # A trailing file name under a module directory usually carries the role only.
    owner = path.rsplit("/",1)[0] if "/" in path else ""
    for value in (key, PurePosixPath(path).stem, owner):
        found = _COMPONENT.search(value)
        if not found:
            continue
        chunks = found.group(1).replace("/",".").split(".")
        parts = []
        for part in chunks:
            if part.lower() in {n for names in _ROLES.values() for n in names} or part in {"tensor","pt","pth","npy","safetensors","npz"}:
                break
            if any(rgx.fullmatch(part) for rgx in _NUM_RE.values()) and not re.fullmatch("experts?",part):
                break
            if part.isdigit() and parts and parts[-1] in {"experts", "expert"}:
                continue
            parts.append(part)
        if parts:
            return ".".join(parts)
    for source in (key.split(".")[-1], PurePosixPath(path).parent.name, PurePosixPath(path).stem):
        if (re.fullmatch(r"(?:w[123]|w[qkvo](?:_[ab])?|q_proj|k_proj|v_proj|o_proj|"
                         r"up_proj|gate_proj|down_proj|qkv_proj|gate|rmsnorm)",source,re.I)):
            return source
    # A module directory immediately beneath a layer (e.g. layer_0/feed_forward)
    # is also a useful component name. Only use the segment after that layer.
    layer_module = re.search(r"(?:^|/)(?:layers?|blocks?)[_-]?\d+/([^/]+)/",path,re.I)
    if layer_module:
        label=layer_module.group(1)
        if (not _role(label) and _run(label)=="unknown" and not label.endswith((".zip",".tar"))
                and not any(rgx.search(label) for rgx in _NUM_RE.values())):
            return label
    if role in {"A","dA","W","dW","Y","dY"} and _NUM_RE["layer"].search(path+"."+key):
        return "layer"
    return "unscoped"


def _normal_name(stem, key):
    # A step or format embedded in a file name must not split a temporal series.
    for rgx in _NUM_RE.values():
        stem = rgx.sub("",stem)
    stem = re.sub(r"[_./-]+","_",_FORMAT_RUN.sub("",stem)).strip("_")
    return stem+("::"+key if key else "")


def infer_meta(path, key="", *, metadata=None):
    path = str(path).replace("\\","/").replace("::","/")
    key = str(key)
    stem = PurePosixPath(path).stem
    text = path+"."+key
    data = {}
    for label, rgx in _NUM_RE.items():
        values = [int(m.group(1)) for m in rgx.finditer(text)]
        data[label] = values[-1] if values else None
    role = _role(key) or _role(stem) or _role(PurePosixPath(path).parent.name) or "tensor"
    if re.search(r"(?:^|[.\[/_-])(?:grad|grads|gradient|gradients)(?=$|[.\]/_-])",key,re.I):
        role = {"W":"dW","A":"dA","Y":"dY"}.get(role,role)
    # A suffix `_a` on a named weight projection (wq_a, wkv_a) denotes its low-rank path.
    if _role(stem) in {"W","dW"} and role=="A" and re.search(r"(?:wq_a|wkv_a)(?:[./]|$)",key,re.I):
        role = _role(stem)
    data.update(run=_run(path),role=role,component=_component(path,key,role),key=key,
                name=_normal_name(stem,key))
    if isinstance(metadata, Mapping):
        for field, aliases in _FIELDS.items():
            val = next((metadata[k] for k in aliases if k in metadata and
                        isinstance(metadata[k],(str,int)) and not isinstance(metadata[k],bool)),None)
            if val is None:
                continue
            if field in _DIMS and data[field] is None and re.fullmatch(r"\d+",str(val)):
                data[field] = int(val)
            if field == "component" and data[field] in {"layer","unscoped"}:
                data[field] = str(val)
            if field == "role" and data[field]=="tensor":
                data[field] = _role(str(val)) or str(val)
            if field == "run" and data[field]=="unknown":
                data[field] = _run(str(val))
    return data


def _physical_path(src):
    if isinstance(src,(Path,str)):
        return str(src)
    raw = getattr(src,"raw",src)
    if not isinstance(raw,io.FileIO):
        return None
    candidate=getattr(raw,"name",None)
    if not isinstance(candidate,(str,Path)) or not os.path.exists(candidate):
        candidate=f"/proc/self/fd/{raw.fileno()}"
    if os.path.isfile(candidate) and os.path.samestat(os.stat(candidate),os.fstat(raw.fileno())):
        return str(candidate)
    return None


def _load(path, src):
    ext = PurePosixPath(path).suffix.lower()
    if ext in {".pt",".pth"}:
        import torch
        actual=_physical_path(src)
        if actual is not None:
            with open(actual,"rb") as header:
                modern = header.read(4) == b"PK\x03\x04"
            return torch.load(actual, map_location="cpu", weights_only=True, mmap=modern)
        return torch.load(src, map_location="cpu", weights_only=True)
    if ext == ".npy":
        actual=_physical_path(src)
        return np.load(actual,allow_pickle=False,mmap_mode="r") if actual else np.load(src,allow_pickle=False)
    if ext == ".npz":
        with np.load(src, allow_pickle=False) as z:
            return {key:z[key] for key in z.files}
    if ext == ".safetensors":
        from safetensors.torch import load,load_file
        actual=_physical_path(src)
        if actual:
            return load_file(actual,device="cpu")
        return load(src.read())
    raise ValueError(f"Unsupported tensor file {path!r}")


def _is_tensor(obj):
    return isinstance(obj,np.ndarray) or (hasattr(obj,"detach") and hasattr(obj,"shape") and hasattr(obj,"dtype"))


def _select(node, key):
    if key == "":
        return node
    if isinstance(node,Mapping) and key in node:
        return node[key]
    obj=node
    for part in key.split("."):
        obj = obj[int(part)] if isinstance(obj,(list,tuple)) else obj[part]
    return obj


def _annotations(node):
    """Encoding instructions are attached to this stored operand, never to a training recipe."""
    spec={}
    for branch in (node.get("mx_encoding"),node.get("encoding"),node):
        if isinstance(branch,Mapping):
            for field in ("data_key","scale_key","element_format","scale_encoding","scale_format",
                          "axis","quant_axis","block_size","scale_layout"):
                if field in branch and isinstance(branch[field],(str,int)):
                    spec[field]=branch[field]
    return spec


def _encoded(node, spec):
    if not isinstance(node,Mapping):
        raise ValueError("An encoded operand must contain both payload and scale")
    data_key = spec.get("data_key")
    scale_key = spec.get("scale_key")
    if data_key is None:
        candidates=[k for k in ("q","codes","data","payload","values","fp8_data","tensor") if k in node and _is_tensor(node[k])]
        if len(candidates)==1:
            data_key=candidates[0]
    if scale_key is None:
        candidates=[k for k in ("scale","scales","block_scale","block_scales","dequant_scale") if k in node and _is_tensor(node[k])]
        if len(candidates)==1:
            scale_key=candidates[0]
    if not isinstance(data_key,str) or not isinstance(scale_key,str):
        raise ValueError("Explicit data_key and scale_key required for ambiguous packed object")
    if data_key==scale_key:
        raise ValueError("Payload and scale keys must be distinct")
    val,scale=_select(node,data_key),_select(node,scale_key)
    if not _is_tensor(val) or not _is_tensor(scale):
        raise ValueError("Configured payload or scale is not a tensor")
    cfg=dict(spec)
    if "element_format" not in cfg and dtype_name(val) in {"float8_e4m3fn","float8_e5m2"}:
        cfg["element_format"]=dtype_name(val)
    if "scale_encoding" not in cfg and "scale_format" not in cfg and dtype_name(scale)=="float8_e8m0fnu":
        cfg["scale_encoding"]="e8m0"
    result, info=decode_mx(val,scale,cfg)
    return result,{**info,"data_key":data_key,"scale_key":scale_key}


def _with_alignment(parent, node):
    out=dict(parent)
    for key, field in _ALIGN.items():
        if key not in node:
            continue
        value=node[key]
        digest=hashlib.sha256()
        if _is_tensor(value) or isinstance(value,(list,tuple,np.ndarray)):
            if hasattr(value,"detach"):
                if dtype_name(value) not in {"uint8","uint16","uint32","uint64","int8","int16","int32","int64"}:
                    continue
                value=value.detach().cpu().numpy()
            try:
                arr=np.asarray(value)
            except (TypeError,ValueError):
                continue
            if not arr.size:
                continue
            if arr.dtype.kind in "iu":
                digest.update(str(tuple(arr.shape)).encode())
                for i in range(0,arr.size,262144):
                    digest.update(np.asarray(arr.flat[i:i+262144],dtype="<i8").tobytes())
            elif arr.dtype.kind in "US":
                digest.update(json.dumps(arr.tolist(),ensure_ascii=False).encode())
            else:
                continue
        elif isinstance(value,(int,str)) and not isinstance(value,bool):
            if isinstance(value,str) and not value.strip():
                continue
            digest.update(json.dumps(value,ensure_ascii=False).encode())
        else:
            continue
        out[field]=digest.hexdigest()
    return out


def _dimension_conflict(path,key,meta):
    for label,rgx in _NUM_RE.items():
        candidates=[]
        for text in (path,key):
            hits=rgx.findall(text)
            if hits:
                candidates.append(int(hits[-1]))
        for alias in _FIELDS[label]:
            val=meta.get(alias)
            if isinstance(val,(int,str)) and re.fullmatch(r"\d+",str(val)):
                candidates.append(int(val))
        if len(set(candidates))>1:
            return f"{label} disagrees between file, key, or metadata: {candidates}"
    declared=_run(str(meta.get("run",meta.get("run_name","unknown"))))
    inferred=_run(path)
    if declared!="unknown" and inferred!="unknown" and declared!=inferred:
        return f"run disagrees between file and metadata: {inferred} vs {declared}"
    return None


def iter_tensors(path, source, *, overrides=None, metadata=None, issues=None):
    """Yield metadata and actual values. Rules target an owning dictionary when decoding.

    `issues` is a list of skipped or unsupported tensor leaves. A file open or
    deserialization failure propagates to the caller. Excludes scale and metadata leaves.
    """
    path=str(path).replace("\\","/")
    rules=overrides or []
    if isinstance(rules,Mapping):
        rules=rules.get("rules",[])
    rules=[rule for rule in rules if fnmatch.fnmatchcase(path,rule.get("path","*"))]
    metadata=metadata if isinstance(metadata,Mapping) else {}
    obj=_load(path,source)
    excluded=set()

    def issue(key,reason):
        if issues is not None:
            issues.append({"path":path,"key":key,"reason":str(reason)})

    # Versioned module dumps carry byte-serialized numeric tensors and auxiliary
    # routing metadata. Only the declared records form observations.
    from .schema2_reader import recognizes_schema2, iter_schema2
    if recognizes_schema2(path,obj):
        if rules:
            raise ValueError("Schema2 has an embedded identity and layout; generic layout rules do not apply")
        evidence={}
        for scope in (metadata,obj.get('metadata',{}),obj.get('identity',{})):
            if isinstance(scope,Mapping):
                evidence=_with_alignment(evidence,scope)
        yield from iter_schema2(path,obj,path_meta=infer_meta(path),sample_evidence=evidence,issue=issue)
        return

    def walk(node,key,annotations,alignment):
        if key in excluded:
            return
        if isinstance(node,Mapping):
            annotations=dict(annotations)
            for src in (node.get("meta"),node.get("metadata"),node):
                if isinstance(src,Mapping):
                    annotations.update({k:v for k,v in src.items() if isinstance(v,(int,str))})
                    alignment=_with_alignment(alignment,src)
        meta = infer_meta(path,key,metadata=annotations)
        if alignment:
            meta["identity_evidence"]=alignment
        config=None
        for rule in rules:
            if not fnmatch.fnmatchcase(key,rule.get("key","")):
                continue
            if rule.get("skip"):
                return
            fields=rule.get("set",{})
            unknown=set(fields)-_FIELDS_ALLOWED
            if unknown:
                raise ValueError(f"Unknown identity fields {sorted(unknown)}")
            meta.update(fields)
            if "decode" in rule:
                if config is not None:
                    raise ValueError(f"Multiple decoding rules match {key!r} in {path!r}")
                config=rule["decode"]
        if isinstance(node,Mapping) and config is None:
            spec=_annotations(node)
            external=annotations.get("mx_encoding",{})
            if isinstance(external,Mapping) and key=="":
                spec={**external,**spec}
            # Only activate automatic decoding for a packed payload or an explicit
            # unscaled numeric payload, including an element+scale name mapping.
            packed_keys = ("q","codes","data","payload","values","fp8_data","tensor")
            packed=any((key+"."+k if key else k) not in excluded and _is_tensor(node.get(k)) and (dtype_name(node[k])=="uint8" or
                       dtype_name(node[k]).startswith("float8_")) for k in packed_keys)
            if "scale_key" in spec and "data_key" in spec:
                config=spec
            elif (packed or spec.get("element_format")=="numeric") and any(k in node for k in
                    ("scale","scales","block_scale","block_scales","dequant_scale")):
                config=spec
        if config is not None or _is_tensor(node):
            conflict=_dimension_conflict(path,key,annotations)
            if conflict:
                issue(key,conflict)
                return
        if config is not None:
            try:
                val,info=_encoded(node,config)
            except (KeyError,ValueError,TypeError,IndexError) as exc:
                issue(key,f"MXFP8 decode skipped: {exc}")
                # Keep unrelated model tensors even if this dictionary's packed
                # operand is malformed. All possible value/scale leaves are excluded.
                consumed={"q","codes","data","payload","values","fp8_data","tensor","scale",
                          "scales","block_scale","block_scales","dequant_scale"}
                consumed.update(str(config[k]) for k in ("data_key","scale_key") if k in config)
            else:
                yield {**meta,**info,"shape":list(val.shape)},val
                consumed={info["data_key"],info["scale_key"]}
            excluded.update((key+"."+k if key else k) for k in consumed)
        else:
            consumed=set()
        if _is_tensor(node):
            dtype=dtype_name(node)
            if dtype not in _REAL:
                issue(key,f"Stored {dtype} requires an explicit encoding or is auxiliary")
                return
            if _AUX.search(key) or _AUX.search(PurePosixPath(path).stem):
                issue(key,"Auxiliary storage field")
                return
            if not isinstance(node,np.ndarray) and (str(node.layout)!="torch.strided" or node.is_quantized):
                issue(key,"Only dense strided real-valued tensor storage is supported")
                return
            yield {**meta,"shape":list(node.shape),"source_dtype":dtype,"dtype":dtype,
                   "representation":"stored_"+dtype},node
            return
        if isinstance(node,Mapping):
            for k,v in node.items():
                k=str(k)
                if k.lower() in _META_KEYS or k in consumed or k in _ALIGN:
                    continue
                yield from walk(v,k if not key else key+"."+k,annotations,alignment)
        elif isinstance(node,(list,tuple)):
            for i,v in enumerate(node):
                yield from walk(v,f"{key}[{i}]",annotations,alignment)

    yield from walk(obj,"",metadata,_with_alignment({},metadata))
