"""Time the exported specialists, packet handling, cold load and the lookup router on pre-final rows."""
import multiprocessing as mp
import socket
import struct
from time import perf_counter_ns

import numpy as np
from scipy.special import expit

from history_inputs import distribution
from specialists import Packed

HEADER=struct.Struct("<qq")
REPLY=struct.Struct("<d")
SIZE=HEADER.size+14*4


def receive(conn,n):
    buf=bytearray()
    while len(buf)<n:
        part=conn.recv(n-len(buf))
        if not part:
            raise EOFError("incomplete loopback frame")
        buf.extend(part)
    return buf


def worker(pipe,handle,path,name,index_by_id,t,h,parameters,base_cut,nsamples):
    loads=[]
    for _ in range(11):
        stamp=perf_counter_ns()
        model=Packed(handle,path)
        loads.append((perf_counter_ns()-stamp)/1e6)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0)); sock.listen(1)
        pipe.send(sock.getsockname()[1])
        conn,_=sock.accept()
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            durations=[]
            for _ in range(nsamples):
                buf=receive(conn,SIZE)
                start=perf_counter_ns()
                identifier,when=HEADER.unpack_from(buf)
                row=np.frombuffer(buf,dtype="<f4",offset=HEADER.size)
                flag=expit(row@parameters[0]+parameters[1])>base_cut
                if name=="history24":
                    pos=index_by_id[identifier]
                    assert t[pos]==when
                    row=np.concatenate((row,h[pos]))
                z=model.margin(row,int(flag))[0]
                payload=REPLY.pack(z)
                durations.append((perf_counter_ns()-start)/1e6)
                conn.sendall(payload)
    pipe.send((durations,loads))
    pipe.close()


def profile(handle,out,name,x,t,ids,h,weights,base_cut,indices,expected,history):
    index={int(ids[i]):int(i) for i in indices}
    ctx=mp.get_context("fork")
    parent,child=ctx.Pipe()
    proc=ctx.Process(target=worker,args=(child,handle,out/(name+"_e3.npz"),name,index,
                                         t,h,weights,base_cut,len(indices)))
    proc.start()
    child.close()
    if not parent.poll(90):
        raise RuntimeError("missing local worker readiness")
    port=parent.recv()
    vals,roundtrip=[],[]
    with socket.create_connection(("127.0.0.1",port),timeout=25) as sock:
        sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        for i in indices:
            start=perf_counter_ns()
            msg=HEADER.pack(int(ids[i]),int(t[i]))+x[i].astype("<f4",copy=False).tobytes()
            sock.sendall(msg)
            val=REPLY.unpack(receive(sock,REPLY.size))[0]
            roundtrip.append((perf_counter_ns()-start)/1e6)
            vals.append(val)
    if not parent.poll(60):
        raise RuntimeError("server measurements missing")
    service,load=parent.recv()
    parent.close()
    proc.join(10)
    assert proc.exitcode==0
    err=float(np.max(np.abs(expected[indices]-vals)))
    assert err<1e-10,err
    wire=np.maximum(.00001,np.asarray(roundtrip)-service)
    return {"samples":len(indices),"input_bytes":SIZE,"response_bytes":REPLY.size,
            "service":distribution(service),"wire":distribution(wire),"load":distribution(load),
            "roundtrip":distribution(roundtrip),"parity_error":err,
            "history_lookup":history["lookup_ms"] if name=="history24" else None,
            "maintenance":history["ingest_ms"] if name=="history24" else None}


def repeated(handle,out,models,x,t,ids,h,weights,base_cut,indices,expected,history):
    records={name:[] for name in models}
    for r in range(4):
        for name in (models if r%2==0 else tuple(reversed(models))):
            measures=profile(handle,out,name,x,t,ids,h,weights,base_cut,
                             indices,expected[name],history)
            records[name].append(measures)
    result={}
    for name,runs in records.items():
        total=dict(runs[0])
        for term in ("wire","load","roundtrip","service"):
            total[term]={"n":sum(item[term]["n"] for item in runs)}
            for stat in ("p50","p95","mean"):
                total[term][stat]=float(np.median([item[term][stat] for item in runs]))
        total.update(samples=sum(item["samples"] for item in runs),repetitions=4,
                     parity_error=max(item["parity_error"] for item in runs),
                     timing_aggregation="median of four per-run summaries with AB/BA order",
                     runs=[{k:it[k] for k in ("wire","load","roundtrip","service","parity_error")} for it in runs])
        result[name]=total
    return result
