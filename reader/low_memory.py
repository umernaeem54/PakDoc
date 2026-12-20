"""Use the pinned Qwen weights in place instead of loading a second large protobuf.

This reader only handles the exact verified model in models/manifest.json. The
original ONNX file remains untouched. The compact graph stores references to the
same bytes using https://onnx.ai/onnx/repo-docs/ExternalData.html
Field numbers follow https://github.com/onnx/onnx/blob/main/onnx/onnx.proto
"""
from functools import lru_cache
from hashlib import file_digest
import json
import mmap
import os

import gc
from pakdoc import Generator, Tokenizer, MODELS, ort


def read_number(data,pos):
    value=0
    for shift in range(0,70,7):
        byte=data[pos]
        pos+=1
        value|=(byte & 127)<<shift
        if byte<128:
            return value,pos
    raise ValueError("Invalid protobuf length")


def fields(data,start,end):
    pos=start
    while pos<end:
        begin=pos
        tag,pos=read_number(data,pos)
        wire=tag&7
        payload=pos
        if wire==2:
            size,payload=read_number(data,pos)
            pos=payload+size
        elif wire==0:
            _,pos=read_number(data,pos)
        elif wire in (1,5):
            pos+=8 if wire==1 else 4
        else:
            raise ValueError("Unexpected protobuf wire type")
        if pos>end:
            raise ValueError("Field outside its parent")
        yield tag>>3,begin,payload,pos


def integer(value):
    buf=bytearray()
    while value>=128:
        buf.append(128 | (value&127))
        value>>=7
    buf.append(value)
    return bytes(buf)


def block(tag,payload):
    return integer(tag*8+2)+integer(len(payload))+payload


def compact(data,name,start,end,level=0):
    """Visit Model.graph (7), Graph.initializer (5), Tensor.raw_data (9) only."""
    out=bytearray()
    for tag,first,offset,stop in fields(data,start,end):
        if level<2 and tag==(7,5)[level]:
            out.extend(block(tag,compact(data,name,offset,stop,level+1)))
        elif level==2 and tag==14:
            continue  # Drop the original explicit DEFAULT. Embedded tensors default to it.
        elif level==2 and tag==9 and stop-offset>=4096:
            for key,value in (("location",name),("offset",str(offset)),("length",str(stop-offset))):
                out.extend(block(13,block(1,key.encode())+block(2,value.encode())))
            out.extend(integer(14*8)+integer(1))
        else:
            out.extend(data[first:stop])
    return bytes(out)


@lru_cache(maxsize=1)
def graph():
    original=MODELS/"generator/onnx/model_q4.onnx"
    target=original.with_suffix(".external.onnx")
    manifest=json.loads((MODELS/"manifest.json").read_text(encoding="utf8"))
    expected=next(item["sha256"] for item in manifest if item["path"]=="models/generator/onnx/model_q4.onnx")
    with original.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=expected:
            raise ValueError("Generator hash mismatch. Run python prepare_models.py.")
        with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
            model=compact(data,original.name,0,len(data))
    if len(model)>32*1024*1024:
        raise ValueError("Unexpected graph size")
    if not target.is_file() or target.read_bytes()!=model:
        tmp=target.with_suffix(f".{os.getpid()}.part")
        tmp.write_bytes(model)
        tmp.replace(target)
    return target


class MappedGenerator(Generator):
    def __init__(self):
        self.tokenizer=Tokenizer.from_file(str(MODELS/"generator/tokenizer.json"))
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=4
        opts.inter_op_num_threads=1
        opts.enable_cpu_mem_arena=False
        opts.enable_mem_pattern=False
        opts.add_session_config_entry("session.intra_op.allow_spinning","0")
        opts.add_session_config_entry("session.disable_prepacking","1")
        self.model=ort.InferenceSession(str(graph()),opts,providers=["CPUExecutionProvider"])
        self.past_names=[x.name for x in self.model.get_inputs() if x.name.startswith("past_key_values")]


def low_memory_draft(engine,q,context):
    """Run the existing greedy decoder and strict prompt, freeing models between stages."""
    from prompts import generate
    from reliability.answer import LIMIT
    engine.encoder=engine.scorer=engine.check=engine.generator=None
    gc.collect()
    try:
        engine.generator=MappedGenerator()
        return generate(engine.generator,q,context,"strict",LIMIT)
    except Exception as err:
        text=str(err).lower()
        if isinstance(err,MemoryError) or any(s in text for s in
                 ("bad allocation","out of memory","failed to allocate","bad_alloc","not enough memory")):
            return "","memory_fallback"
        raise
    finally:
        engine.generator=None
        gc.collect()
